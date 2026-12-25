// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_split_policy.hpp"
#include "nc_live_cache.hpp"
#include "nc_dense_lowbit_sm86.cuh"
#include "nc_tp_transport.cuh"
#include "nc_tp_rsag.cuh"
#include "nc_butterfly_sm86.cuh"
#include <atomic>
#include <mutex>
#include <map>
#include <condition_variable>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include "nc_mqa_fast_sm86.cuh"
#include "nc_turboquant_sm86.cuh"
#include "nc_mxfp4_decode_sm86.cuh"
#include "nc_qtip_sm86.cuh"
#include "nc_hip_wmma_moe.cuh"
#include "nc_hip_gdp_fused.cuh"
#include "nc_gdp_prefill_hip.cuh"
#include "nc_gdp_wy_sm86.cuh"
#include <cuda_fp8.h>
#include "nc_gguf.hpp"
#include "nc_gguf_prior.hpp"
#include "nc_suffix_draft.hpp"
#include "nc_specter.hpp"
#include "nc_frspec.hpp"
#include "nc_speculative.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include "nc_prefetch_sm86.cuh"

namespace strata::nemochonk {

#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)


// The max is already available from argmax. Return just the ID and probability
// in the existing 33-entry-per-row argmax workspace.
static __global__ void draft_sum(const float* logits, int n, float* val) {
    __shared__ float warp[8];
    float x = 0;
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)
        x += __expf(logits[i]-val[0]);
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    if(!(threadIdx.x&31))warp[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        x=threadIdx.x<8 ? warp[threadIdx.x] : 0;
        for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
        if(threadIdx.x==0)val[blockIdx.x+1]=x;
    }
}
static __global__ void draft_probability(const float* val, int* ids) {
    float x=val[threadIdx.x+1];
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    if(threadIdx.x==0)ids[1]=__float_as_int(1.f/x);
}

__global__ void pack_dense(const __nv_bfloat16* in, int8_t* q, __half* scales,
                           uint8_t* fp, uint8_t* ue, const float* official, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; // n multiple of 32
    float x = __bfloat162float(in[i]);
    int b = i / 32;
    if (fp) {
        float d = official[b];
        if (!(i & 31)) ue[b] = (__float_as_uint(d) >> 23) & 255;
        fp[i] = __nv_cvt_float_to_fp8(x / d, __NV_SATFINITE, __NV_E4M3);
    } else {
        float a = fabsf(x);
        for (int s=16; s; s>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,s));
        float d = a/127.f;
        if (!(i & 31)) scales[b] = __float2half(d);
        q[i] = d > 0 ? max(-127,min(127,__float2int_rn(x/d))) : 0;
    }
}


__global__ void prepare_tasks(const uint8_t* pool, size_t stride, size_t s1, size_t w2, size_t s2,
                              const int* ids, int K, int count, const uint8_t** a,const uint8_t** b,
                              const uint8_t** c, const uint8_t** d, int* tok) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count){
        const uint8_t* p=pool+stride*ids[i];
        a[i]=p; b[i]=p+s1; c[i]=p+w2; d[i]=p+s2; tok[i]=i/K;
    }
}
__global__ void ordered_sum(const float* partial, float* out, const int* tok,
                            int n,int L,int K) {
    int t=blockIdx.y,h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=L)return;
    float sum=0;
    if(K){
        for(int i=t*K;i<(t+1)*K;i++)sum+=partial[i*L+h];
    }else{
        for(int i=0;i<n;i++)if(tok[i]==t)sum+=partial[i*L+h];
    }
    out[t*L+h]=sum;
}


__global__ void write_probe(volatile unsigned* out, unsigned salt) {
    for(int i=0;i<1536;i++)out[i]=i^salt;
    __threadfence_system();
}

static bool probe_direction(int src,int dst,unsigned* a,unsigned* b) {
    unsigned h[1536];
    if(cudaSetDevice(src)!=cudaSuccess)return false;
    for(unsigned i=0;i<1536;i++)h[i]=i^0x701513u;
    if(cudaMemcpy(a,h,sizeof(h),cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaMemcpyPeer(b,dst,a,src,sizeof(h))!=cudaSuccess)return false;
    for(int pass=0;pass<2;pass++){
        if(pass){
            if(cudaSetDevice(src)!=cudaSuccess)return false;
            write_probe<<<1,1>>>(b,0x175925u);
            if(cudaDeviceSynchronize()!=cudaSuccess)return false;
        }
        if(cudaSetDevice(dst)!=cudaSuccess ||
           cudaMemcpy(h,b,sizeof(h),cudaMemcpyDeviceToHost)!=cudaSuccess)return false;
        for(unsigned i=0;i<1536;i++) if(h[i]!=(i^(pass?0x175925u:0x701513u)))return false;
    }
    return true;
}


__global__ void gather_emb(const __nv_bfloat16* table,const int* ids,__nv_bfloat16* out,int H){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<H)out[blockIdx.y*H+i]=table[size_t(ids[blockIdx.y])*H+i];
}

}  // namespace strata::nemochonk
#include "nc_gpu_ctx.cuh"
namespace strata::nemochonk {

struct NcEngine::Impl {
    SafetensorsDir st;
    GgufDir gguf;
    NcQtipSidecar qtip_sidecar;
    bool qtip_vram_en = false;
    bool qtip_cpu_en = false;
    bool is_gguf = false;
    ExpertBytes eb;
    std::vector<GpuCtx> gpus;
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint16_t[]> tok_embeddings;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool early_cpu = false, profile_split = false, reclaim = false;
    SplitArena arena;
    bool phase(int rows, NcStats& stats, std::string& err) {
        if(!reclaim)return true;
        bool leaving=arena.decoding && rows>4;
        bool reload=arena.enter(rows);
        if(leaving && stage_min)for(auto& g:gpus){
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for(auto e:g.used)NC_CUDA_CHECK(cudaEventRecord(e,g.stream));
        }
        if(!reload)return true;
        // Staging's DMA -> ready -> main-stream dependency also protects WY
        // reuse. On return to prefill, fence slab writers against decode reads.
        for(auto& b:blocks){
            auto& m=b.moe;
            if(!m.borrowed)continue;
            auto& g=gpus[b.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t off=0;
            for(int e:m.refill){
                NC_CUDA_CHECK(cudaMemcpyAsync(m.borrowed+off,m.host_w1_p(e),eb.total(),
                                              cudaMemcpyHostToDevice,g.stream));
                off+=eb.total();
            }
            stats.reload_bytes+=off;
        }
        return true;
    }
    bool mx_q8=false, pp_bf16=false, local_wide=false;
    int stripes=16;
    int fp8_linear_count = 0;
    int sk_expert_count = 0;

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    // Phase 5: Reusable WMMA worklist builders & lazy pinned Layer-First Macro Prefill buffers
    std::vector<std::vector<hip_wmma::PairRef>> wmma_exp_pairs;
    hip_wmma::BatchWorklist wmma_wl;
    std::vector<int> wmma_tok_stamp;
    std::vector<int> wmma_tok_to_aidx;
    std::vector<std::vector<std::pair<int, int>>> wmma_tok_k_pair;
    int wmma_stamp_gen = 0;

    int      macro_cap_toks = 0;
    float*   h_macro_streams = nullptr;      // [macro_cap_toks * R * H] pinned
    uint16_t* h_macro_latent_in = nullptr;   // [macro_cap_toks * L] pinned BF16
    float*   h_macro_latent_accum = nullptr; // [macro_cap_toks * L] pinned FP32
    int32_t* h_macro_topk_ids = nullptr;     // [macro_cap_toks * 10] pinned
    float*   h_macro_topk_wts = nullptr;     // [macro_cap_toks * 10] pinned

    bool ensure_macro_host_bufs(int need_toks, int R, int H, int L) {
        if (macro_cap_toks >= need_toks && h_macro_streams) return true;
        free_macro_host_bufs();
        auto alloc_p = [](auto*& ptr, size_t cnt) -> bool {
            return cudaMallocHost(&ptr, cnt * sizeof(*ptr)) == cudaSuccess;
        };
        if (!alloc_p(h_macro_streams, (size_t)need_toks * R * H) ||
            !alloc_p(h_macro_latent_in, (size_t)need_toks * L) ||
            !alloc_p(h_macro_latent_accum, (size_t)need_toks * L) ||
            !alloc_p(h_macro_topk_ids, (size_t)need_toks * 10) ||
            !alloc_p(h_macro_topk_wts, (size_t)need_toks * 10)) {
            free_macro_host_bufs();
            return false;
        }
        macro_cap_toks = need_toks;
        return true;
    }

    void free_macro_host_bufs() {
        auto fp = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fp(h_macro_streams);
        fp(h_macro_latent_in);
        fp(h_macro_latent_accum);
        fp(h_macro_topk_ids);
        fp(h_macro_topk_wts);
        macro_cap_toks = 0;
    }

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        free_macro_host_bufs();
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (is_gguf) {
            if (!gguf.read_bf16(name, tmp.data(), elems, err)) return false;
        } else {
            if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        }
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (is_gguf) {
            tmp.resize(elems);
            if (!gguf.read_f32(name, tmp.data(), elems, err)) return false;
        } else {
            if (!st.read_as_f32(name, tmp, elems, err)) return false;
        }
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 linear loader!

    int capacity = 0;
    bool capturing_step = false;
    int* host_pos = nullptr;
    cudaGraphExec_t steps[6]={};
    uint64_t replays[6]={};
    bool verify_ready=false;
    bool stable = false, quant_a = false, quant_b = false, quant_c = false;
    int q8_count = 0, low_count = 0;
    int low_bits=0, head_bits=0;
    bool low_trunk=false, low_head=false, low_extra=false;
    size_t low_bytes_saved=0;
    bool q8all=false, replicated=false;
    int stage_min=0, stage_warm=0;
    int cache_warm=0, cache_budget=0;
    bool prefill=false;
    live::Round admissions;
    bool split_fast=false;
    std::map<std::string,std::vector<uint64_t>> profile;
    std::ofstream trace;
    NcSuffixDrafter suffix;
    std::vector<int> mtp_pending_toks;
    bool async_route = false;
    bool fuse_ops = true;
    bool apto_steal = false;
    bool reclaim_prefill = false;
    bool kv_tq4 = false;
    bool quest_pages = false;
    int apto_min_cold = 12;
    float apto_gpu_share = 0.25f;
    float ema_hit_rate = 0.85f;

    // Online throughput-maximizing Specter K* cost model (zero VRAM, lossless)
    SpecterCostModel specter;
    int rank=-1;
    float* partial=nullptr;
    unsigned* gate_counts=nullptr;
    int packing(const std::string& name) const {
        if (q8all && (name=="mtp_linear.weight" || name.find("mtp_layers.")==0)) return 2;
        if (name == "output.weight") return head_bits ? head_bits : low_head ? low_bits : quant_c ? 2 : 0;
        if (is_gguf && name.find("blk.")==0) {
            if (name.find("indexer.proj")!=std::string::npos) return 0;
            if (low_bits) {
                if (name.find(".ssm_")!=std::string::npos || name.find(".attn_qkv.")!=std::string::npos ||
                    name.find(".attn_gate.")!=std::string::npos) return low_bits;
                if (name.find(".attn_output.")!=std::string::npos) {
                    auto dot = name.find('.', 4);
                    if (dot != std::string::npos && gguf.has_tensor(name.substr(0, dot) + ".ssm_a.weight"))
                        return low_bits;
                }
                if (low_trunk && (name.find(".ffn_up_shexp.")!=std::string::npos ||
                                  name.find(".ffn_down_shexp.")!=std::string::npos ||
                                  name.find(".ffn_up.")!=std::string::npos ||
                                  name.find(".ffn_down.")!=std::string::npos ||
                                  name.find(".ffn_gate.")!=std::string::npos)) return low_bits;
                if (low_extra && (name.find(".attn_q.")!=std::string::npos ||
                                  name.find(".attn_k.")!=std::string::npos ||
                                  name.find(".attn_v.")!=std::string::npos ||
                                  name.find(".attn_output.")!=std::string::npos ||
                                  name.find(".ffn_latent_down.")!=std::string::npos ||
                                  name.find(".ffn_latent_up.")!=std::string::npos ||
                                  name.find(".nextn.eh_proj.")!=std::string::npos) &&
                    name.find(".indexer.")==std::string::npos) return low_bits;
            }
            if (q8all) return 2;
            return 0;
        }
        if (name.find("layers.")!=0 || name.size()<7) return 0;
        if (low_bits) {
            auto attn=name.find(".attention.w");
            // Select the whole stacked GDP projection by its gate. DSA
            // uses the same wq/wk/wv/wo suffixes but has no GDP gate.
            if(attn!=std::string::npos && st.find(name.substr(0,attn)+".attention.wo_gate.weight"))return low_bits;
            if(low_trunk && (name.find(".shared_experts.")!=std::string::npos ||
                             name.find(".ffn.ffn.")!=std::string::npos))return low_bits;
        }
        if (st.find(name.substr(0,name.size()-7)+".qscale_weight")) return q8all ? 2 : quant_a ? 1 : 0;
        if (quant_b && (name.find(".routed_expert_down_proj.")!=std::string::npos ||
                        name.find(".routed_expert_up_proj.")!=std::string::npos ||
                        name.find(".attention.w")!=std::string::npos)) return 2;
        return 0;
    }

    // build_ja_protected_draft_vocab() is defined in nc_frspec.hpp

    bool pack_linear(GpuCtx& g, const std::vector<std::pair<std::string,int>>& items,
                     NcLinearWeight& out, int mode, std::string& err,
                     const std::vector<int32_t>* subset_rows = nullptr,
                     NcLinearWeight* subset_out = nullptr) {
        int K=out.K, N=out.N;
        if (K%32 || N<=0 || K<=0 || int64_t(N)*K>INT32_MAX-256) {
            err="unsupported packed shape"; return false;
        }
        const int n=N*K;
        std::vector<uint16_t> buf(n);
        std::vector<float> scales;
        if (mode==1) scales.resize(n/32);
        size_t off=0;
        for (auto& it:items) {
            size_t cnt=size_t(it.second)*K;
            if (is_gguf) {
                if (!gguf.read_bf16(it.first,buf.data()+off,cnt,err)) return false;
            } else {
                if (!st.read_bf16(it.first,buf.data()+off,cnt,err)) return false;
            }
            if (mode==1) {
                auto loc=st.find(it.first.substr(0,it.first.size()-7)+".qscale_weight");
                if (!loc || loc->dtype!="F32" || loc->shape!=std::vector<int64_t>{it.second,K/32} ||
                    !st.read_into(*loc,scales.data()+off/32,cnt/8,err)) {
                    err="invalid qscale: "+it.first; return false;
                }
            }
            off+=cnt;
        }
        if (mode==1) {
            for (float v:scales) {
                uint32_t u; std::memcpy(&u,&v,4);
                if (u<0x00800000 || u>=0x7f800000 || (u&0x7fffff)) {
                    err="invalid UE8M0 value in "+items.front().first; return false;
                }
            }
            out.fp8=g.dev_alloc<uint8_t>(n,err);
            out.e8m0=g.dev_alloc<uint8_t>(n/32,err);
            if (!out.fp8 || !out.e8m0) return false;
            out.is_fp8=true; out.paired_fp8=true;
            fp8_linear_count+=items.size();
        } else {
            out.bits=mode==2?8:mode;
            const size_t bytes=size_t(n)/8*out.bits;
            out.q8=g.dev_alloc<int8_t>(bytes,err);
            out.scale=g.dev_alloc<__half>(n/32,err);
            if (!out.q8 || !out.scale) return false;
            if(q8all){
                if(K>12288){err="activation workspace exceeded";return false;}
                if(!g.act)g.act=g.dev_alloc<int8_t>(4*12288*9/8,err);
                if(!g.act)return false;
                out.act=g.act;
            }
            if(out.bits==8)q8_count+=items.size();
            else {low_count+=items.size();low_bytes_saved+=n-bytes;}
        }
        if (items.front().first!="output.weight")
            g.max_fp8_elems=std::max(g.max_fp8_elems,size_t(n));
        __nv_bfloat16* tmp=nullptr;
        float* ds=nullptr;
        struct Temp {
            __nv_bfloat16*& w; float*& s;
            ~Temp(){if(w)cudaFree(w);if(s)cudaFree(s);}
        } guard{tmp,ds};
        NC_CUDA_CHECK(cudaMalloc(&tmp,size_t(n)*2));
        NC_CUDA_CHECK(cudaMemcpyAsync(tmp,buf.data(),size_t(n)*2,cudaMemcpyHostToDevice,g.stream));
        if (mode==1) {
            NC_CUDA_CHECK(cudaMalloc(&ds,n/8));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds,scales.data(),n/8,cudaMemcpyHostToDevice,g.stream));
        }
        if(mode==6)sm86::nc_dense_pack_sm86(tmp,sm86::Q6_B32::from(out.q8,out.scale,n),n,g.stream);
        else if(mode==4)sm86::nc_dense_pack_sm86(tmp,sm86::Q4_H64::from(out.q8,out.scale,n),n,g.stream);
        else pack_dense<<<(n+255)/256,256,0,g.stream>>>(tmp,out.q8,out.scale,out.fp8,out.e8m0,ds,n);
        NC_CUDA_CHECK(cudaGetLastError());
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));

        // Optional FR-Spec subset packing directly from host `buf` (zero extra disk read)
        if (subset_rows && !subset_rows->empty() && subset_out && mode != 1) {
            const int Ns = (int)subset_rows->size();
            const int ns = Ns * K;
            *subset_out = NcLinearWeight{};
            subset_out->tp = out.tp;
            subset_out->N = Ns;
            subset_out->K = K;
            subset_out->bits = out.bits;
            const size_t sbytes = (size_t)ns / 8 * (size_t)subset_out->bits;
            subset_out->q8 = g.dev_alloc<int8_t>(sbytes, err);
            subset_out->scale = g.dev_alloc<__half>((size_t)ns / 32, err);
            if (!subset_out->q8 || !subset_out->scale) return false;
            subset_out->act = out.act;

            std::vector<uint16_t> sbuf((size_t)ns);
            for (int r = 0; r < Ns; ++r) {
                const int src_r = (*subset_rows)[(size_t)r];
                std::memcpy(sbuf.data() + (size_t)r * K, buf.data() + (size_t)src_r * K, (size_t)K * 2);
            }
            // Reuse `tmp` device buffer (already >= size(sbuf))
            NC_CUDA_CHECK(cudaMemcpyAsync(tmp, sbuf.data(), (size_t)ns * 2, cudaMemcpyHostToDevice, g.stream));
            if (mode == 6) sm86::nc_dense_pack_sm86(tmp, sm86::Q6_B32::from(subset_out->q8, subset_out->scale, ns), ns, g.stream);
            else if (mode == 4) sm86::nc_dense_pack_sm86(tmp, sm86::Q4_H64::from(subset_out->q8, subset_out->scale, ns), ns, g.stream);
            else pack_dense<<<(ns + 255) / 256, 256, 0, g.stream>>>(tmp, subset_out->q8, subset_out->scale, nullptr, nullptr, nullptr, ns);
            NC_CUDA_CHECK(cudaGetLastError());
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       const std::vector<int32_t>* subset_rows = nullptr,
                       NcLinearWeight* subset_out = nullptr) {
        out = NcLinearWeight{};
        out.tp=rank>=0;
        out.N = N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        if (is_gguf) {
            if (K % 32 == 0) {
                if (int mode = packing(weight_name)) {
                    if (mode == 4 && (K % 64 != 0)) mode = 6;
                    return pack_linear(g, {{weight_name, N}}, out, mode, err, subset_rows, subset_out);
                }
            }
            out.is_fp8 = false;
            if (!upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err)) return false;
            if (subset_rows && !subset_rows->empty() && subset_out) {
                const int Ns = (int)subset_rows->size();
                *subset_out = NcLinearWeight{};
                subset_out->tp = out.tp;
                subset_out->N = Ns;
                subset_out->K = K;
                subset_out->bf16 = g.dev_alloc<__nv_bfloat16>((size_t)Ns * K, err);
                if (!subset_out->bf16) return false;
                for (int r = 0; r < Ns; ++r) {
                    const int src_r = (*subset_rows)[(size_t)r];
                    NC_CUDA_CHECK(cudaMemcpyAsync(subset_out->bf16 + (size_t)r * K,
                                                  out.bf16 + (size_t)src_r * K,
                                                  (size_t)K * 2, cudaMemcpyDeviceToDevice, g.stream));
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            }
            return true;
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            if (int mode=packing(weight_name))
                return pack_linear(g,{{weight_name,N}},out,mode,err);
            out.is_fp8 = false;
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.is_fp8 = true;
            fp8_linear_count++;
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        if (is_gguf) {
            int total_N = 0;
            for (const auto& it : items) {
                if (!gguf.has_tensor(it.first)) { err = "missing GGUF linear weight: " + it.first; return false; }
                total_N += it.second;
            }
            out = NcLinearWeight{};
            out.tp = rank>=0;
            out.N = total_N;
            out.K = K;
            out.is_fp8 = false;
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
            if (K % 32 == 0) {
                int mode = packing(items.front().first);
                bool same = (mode != 0);
                for (const auto& it : items) if (packing(it.first) != mode) same = false;
                if (same) {
                    if (!pack_linear(g, items, out, mode, err)) return false;
                    stacked = true;
                    return true;
                }
            }
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                if (!gguf.read_bf16(it.first, buf.data() + row_off * (size_t)K, elems, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
        int mode=packing(items.front().first);
        for (auto& item:items) if (packing(item.first)!=mode) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.tp=rank>=0;
        out.N = total_N;
        out.K = K;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            if (mode) {
                stacked=pack_linear(g,items,out,mode,err);
                return stacked;
            }
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                if (!st.read_bf16(it.first, buf.data() + row_off * (size_t)K, elems, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool upload_f32_inv_sigmoid(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err, float pre_scale = 1.0f) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp(elems);
        if (!gguf.read_f32(name, tmp.data(), elems, err)) return false;
        for (size_t i = 0; i < elems; ++i) {
            float p = std::min(1.0f - 1e-7f, std::max(1e-7f, tmp[i] * pre_scale));
            tmp[i] = std::log(p / (1.0f - p));
        }
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool load_wide_conn_gguf(GpuCtx& g, const std::string& blk_prefix, const std::string& kind,
                             float max_forget, WideConnWeights& w, std::string& err) {
        if (!upload_f32_inv_sigmoid(g, blk_prefix + ".hc_" + kind + "_read.weight", 3, w.d_read_logit, err, 1.0f)) return false;
        if (!upload_f32_inv_sigmoid(g, blk_prefix + ".hc_" + kind + "_write.weight", 3, w.d_write_logit, err, 0.5f)) return false;
        std::vector<float> mix(9, 0.0f);
        if (!gguf.read_f32(blk_prefix + ".hc_" + kind + "_mix.weight", mix.data(), 9, err)) return false;
        float ret_logit[3];
        for (int i = 0; i < 3; ++i) {
            float d = mix[(size_t)(i * 3 + i)];
            float p = std::min(1.0f - 1e-6f, std::max(1e-6f, (d - (1.0f - max_forget)) / max_forget));
            ret_logit[i] = std::log(p / (1.0f - p));
        }
        w.d_ret_logit = g.dev_alloc<float>(3, err);
        if (!w.d_ret_logit) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.d_ret_logit, ret_logit, 3 * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = is_gguf ? std::vector<std::pair<std::string, int>>{
            {prefix + ".attn_q.weight", q_dim},
            {prefix + ".attn_k.weight", kv_dim},
            {prefix + ".attn_v.weight", kv_dim},
            {prefix + ".indexer.attn_k.weight", idx_k_dim},
            {prefix + ".indexer.proj.weight", cfg.dsa_n_heads},
        } : std::vector<std::pair<std::string, int>>{
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, d.has_fused_in, err)) return false;
        if (!d.has_fused_in) {
            if (!upload_linear(g, is_gguf ? (prefix + ".attn_q.weight") : (prefix + ".wq.weight"), q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".attn_k.weight") : (prefix + ".wk.weight"), kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".attn_v.weight") : (prefix + ".wv.weight"), kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".indexer.attn_k.weight") : (prefix + ".indexer.wk.weight"), idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".indexer.proj.weight") : (prefix + ".indexer.weights_proj.weight"), cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, is_gguf ? (prefix + ".attn_output.weight") : (prefix + ".wo.weight"), H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, is_gguf ? (prefix + ".indexer.q_norm.weight") : (prefix + ".indexer.q_input_norm.weight"), H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, is_gguf ? (prefix + ".indexer.q_norm.bias") : (prefix + ".indexer.q_input_norm.bias"), H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, is_gguf ? (prefix + ".indexer.attn_q_b.weight") : (prefix + ".indexer.wq_b.weight"), idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = replicated ? 4096 : cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.ckpt_prefix = prefix;

        if (is_gguf) {
            if (has_wide_shortcut) {
                if (!upload_f32_inv_sigmoid(g, prefix + ".hc_moe_read.weight", 3, m.d_shortcut_read_logit, err)) return false;
            }
            if (gguf.has_tensor(prefix + ".ffn_pre_exp_norm.weight")) {
                if (!upload_bf16(g, prefix + ".ffn_pre_exp_norm.weight", H, m.shortcut_pre_norm, err)) return false;
            }
            if (!upload_linear(g, prefix + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
            if (cfg.use_load_balancing_bias) {
                if (!upload_f32(g, prefix + ".exp_probs_b.bias", E, m.router_biases, err)) return false;
            }
            if (!upload_linear(g, prefix + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
            if (!upload_bf16(g, prefix + ".ffn_routed_norm.weight", L, m.latent_norm, err)) return false;
            if (!upload_linear(g, prefix + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
            if (!upload_linear(g, prefix + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
            if (!upload_linear(g, prefix + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;
            m.slices.resize((size_t)E);
            for (int e = 0; e < E; ++e) {
                m.slices[(size_t)e].fmt = ExpertFmt::MXFP4;
                m.slices[(size_t)e].nbytes = eb.total();
            }
            m.expert_to_slot.assign((size_t)E, -1);
            m.expert_hits.assign((size_t)E, 0);
            return true;
        }

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on Flash-422B Q148 and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer = nullptr, int peer_slots = 0) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const float* cpu_add_ptr = nullptr;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        if(split_fast && m.vram_slots<E) {
            auto it=profile.find(m.ckpt_prefix);
            if(it!=profile.end()){
                const auto& freq=it->second;
                std::stable_sort(mxfp4_ids.begin(),mxfp4_ids.end(),[&](int a,int b){return freq[a]>freq[b];});
            } else if (m.moe_ordinal >= 0 && m.moe_ordinal < kNemoChonkPriorLayers &&
                       E == kNemoChonkPriorExperts) {
                const int lay = m.moe_ordinal;
                std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                                 [lay](int a, int b) {
                                     return nemochonk_gguf_prior_u16(lay, a) > nemochonk_gguf_prior_u16(lay, b);
                                 });
            }
        }
        if (m.use_qtip_v2 && m.qtip_tier1_count > 0 && m.qtip_tier1_count < E) {
            const int ord = m.moe_ordinal;
            std::stable_partition(mxfp4_ids.begin(), mxfp4_ids.end(), [&](int e) {
                return (qtip_sidecar.expert_meta(ord, e).flags & QTIP_EXP_FLAG_VRAM_PREFERRED) != 0;
            });
        }
        m.qtip_vram_k3_slots = (m.use_qtip_v2 && m.qtip_tier1_count > 0 && m.qtip_tier1_count < m.vram_slots)
            ? m.qtip_tier1_count : 0;
        if(m.borrowed){
            int n=int(m.refill.size());
            std::copy_n(mxfp4_ids.begin()+m.vram_slots,n,m.refill.begin());
        }
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        if ((cache_warm || cache_budget) && m.vram_slots>0 && m.vram_slots<E) {
            m.adaptive=std::make_unique<live::Policy>();
            m.adaptive->pinned_slots = m.qtip_vram_k3_slots;
            if (cache_budget) {
                m.adaptive->spare=m.vram_slots;
                m.slot_to_expert.push_back(-1);
            }
        }
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer && peer->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled
        const bool skip_host_for_vram = (m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) ||
                                        (promote_thresh <= 0 && !stage_warm && !m.adaptive);
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_vram_pinned((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        for (int s = 0; s < m.vram_slots; ++s) {
            int e = mxfp4_ids[(size_t)s];
            in_vram[(size_t)e] = true;
            if (s < m.qtip_vram_k3_slots) in_vram_pinned[(size_t)e] = true;
            m.expert_to_slot[(size_t)e] = s;
            m.slot_to_expert[(size_t)s] = e;
            m.slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < m.peer_vram_slots; ++s) {
            int e = mxfp4_ids[(size_t)(m.vram_slots + s)];
            in_peer[(size_t)e] = true;
            m.peer_expert_to_slot[(size_t)e] = s;
            m.peer_slot_to_expert[(size_t)s] = e;
        }
        m.lru_clock = 1;

        // Allocate VRAM expert pool on Primary GPU
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (m.use_qtip_v2) {
                m.h_qtip_slots.resize(m.slot_to_expert.size());
                size_t off = 0;
                for (int s = 0; s < m.vram_slots; ++s) {
                    const int e = mxfp4_ids[(size_t)s];
                    const auto& em = qtip_sidecar.expert_meta(m.moe_ordinal, e);
                    m.h_qtip_slots[(size_t)s] = QtipSlotDesc{
                        static_cast<uint32_t>(off >> 8), em.k_w1, em.k_w2, em.codebook_id, 0
                    };
                    off += (size_t)em.byte_size;
                }
                if ((int)m.slot_to_expert.size() > m.vram_slots) {
                    int sp_e = (m.vram_slots < (int)mxfp4_ids.size()) ? mxfp4_ids[(size_t)m.vram_slots] : mxfp4_ids.back();
                    const auto& em = qtip_sidecar.expert_meta(m.moe_ordinal, sp_e);
                    m.h_qtip_slots[(size_t)m.vram_slots] = QtipSlotDesc{
                        static_cast<uint32_t>(off >> 8), em.k_w1, em.k_w2, em.codebook_id, 0
                    };
                    off += (size_t)em.byte_size;
                }
                m.qtip_vram_pool_bytes = off;
                m.d_expert_pool = g.dev_alloc<uint8_t>(m.qtip_vram_pool_bytes, err);
                if (!m.d_expert_pool) return false;
                m.d_qtip_slots = g.dev_alloc<QtipSlotDesc>(m.h_qtip_slots.size(), err);
                if (!m.d_qtip_slots) return false;
                NC_CUDA_CHECK(cudaMemcpy(m.d_qtip_slots, m.h_qtip_slots.data(),
                                         m.h_qtip_slots.size() * sizeof(QtipSlotDesc), cudaMemcpyHostToDevice));
            } else {
                m.qtip_vram_pool_bytes = m.slot_to_expert.size() * m.vram_expert_bytes(eb);
                m.d_expert_pool = g.dev_alloc<uint8_t>(m.qtip_vram_pool_bytes, err);
                if (!m.d_expert_pool) return false;
            }
        }
        // Phase 4 QTIP 3.0bit / v2: load sidecar layer into host shadow, upload su_w1/su_w2 and resident VRAM slots
        if (m.use_qtip_vram) {
            const size_t q_layer_bytes = m.use_qtip_v2
                ? qtip_sidecar.layer_payload_bytes(m.moe_ordinal)
                : (size_t)E * m.qtip_lay.total();
            m.qtip_host_shadow.reset(new uint8_t[q_layer_bytes]);
            m.qtip_host_shadow_bytes = q_layer_bytes;
            if (!qtip_sidecar.read_layer_any(m.moe_ordinal, m.h_qtip_su_w1, m.h_qtip_su_w2,
                                             m.qtip_host_shadow.get(), q_layer_bytes,
                                             m.qtip_exp_offs, m.qtip_exp_meta, err)) {
                return false;
            }
            cudaSetDevice(g.dev_id);
            m.d_qtip_su_w1 = g.dev_alloc<float>((size_t)L, err);
            m.d_qtip_su_w2 = g.dev_alloc<float>((size_t)I, err);
            if (!m.d_qtip_su_w1 || !m.d_qtip_su_w2) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.d_qtip_su_w1, m.h_qtip_su_w1.data(), (size_t)L * sizeof(float), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(m.d_qtip_su_w2, m.h_qtip_su_w2.data(), (size_t)I * sizeof(float), cudaMemcpyHostToDevice));
            for (int s = 0; s < m.vram_slots; ++s) {
                int e = mxfp4_ids[(size_t)s];
                NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_ptr(s, eb),
                                         m.vram_promo_src(e),
                                         m.qtip_exp_bytes(e), cudaMemcpyHostToDevice));
            }
            if (m.use_qtip_cpu) {
                // Pure QTIP3 on this layer: CPU reads directly from qtip_host_shadow, skip MXFP4 host_arena!
                if ((stage_min || (cache_budget && m.adaptive)) && q_layer_bytes) {
                    NC_CUDA_CHECK(cudaHostRegister(m.qtip_host_shadow.get(), q_layer_bytes, cudaHostRegisterPortable));
                    m.qtip_registered = true;
                }
                m.host_arena_bytes = 0;
                return true;
            }
            if (skip_host_for_vram && !stage_min) {
                // Static Hybrid VRAM=QTIP3 / RAM=MXFP4 without staging: no dynamic QTIP DMA needed -> free shadow RAM!
                m.qtip_host_shadow.reset();
                m.qtip_host_shadow_bytes = 0;
            } else if ((stage_min || (cache_budget && m.adaptive)) && q_layer_bytes) {
                NC_CUDA_CHECK(cudaHostRegister(m.qtip_host_shadow.get(), q_layer_bytes, cudaHostRegisterPortable));
                m.qtip_registered = true;
            }
        }
        // Allocate VRAM expert pool on Peer GPU (always pinned on peer, never needs host duplicate!)
        if (m.peer_vram_slots > 0 && peer && peer->active()) {
            cudaSetDevice(peer->dev_id);
            m.d_peer_expert_pool = peer->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || in_vram_pinned[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || in_vram_pinned[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (is_gguf) {
                        if (!gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_up_exps.weight", e, (int64_t)I * L,
                                                    m.host_arena.get() + sl.w1_off, m.host_arena.get() + sl.s1_off, lerr) ||
                            !gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_down_exps.weight", e, (int64_t)L * I,
                                                    m.host_arena.get() + sl.w2_off, m.host_arena.get() + sl.s2_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // In Hybrid mode (use_qtip_vram && !use_qtip_cpu), host_arena (MXFP4) is CPU-only and never DMA'd to GPU;
        // only qtip_host_shadow is pinned (32.8 GiB vs 46.2 GiB MXFP4!), avoiding unnecessary WDDM page locking!
        if((stage_min || (cache_budget && m.adaptive)) && cur_off && !m.use_qtip_vram){
            NC_CUDA_CHECK(cudaHostRegister(m.host_arena.get(),cur_off,cudaHostRegisterPortable));
            m.registered=true;
        }
        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0 && !m.use_qtip_vram) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = mxfp4_ids[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = mxfp4_ids[(size_t)(s0 + j)];
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (is_gguf) {
                                if (!gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_up_exps.weight", e, (int64_t)I * L,
                                                            dst, dst + eb.w1_packed, lerr) ||
                                    !gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_down_exps.weight", e, (int64_t)L * I,
                                                            dst + eb.w1_packed + eb.w1_scale,
                                                            dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, lerr)) {
                                    berrs[(size_t)j] = lerr;
                                }
                            } else {
                                std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                                if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                    !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                    !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                    !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                    berrs[(size_t)j] = lerr;
                                }
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }

        // Stream Peer-resident MXFP4 experts straight to Peer GPU VRAM (0 duplicate host RAM!)
        if (m.peer_vram_slots > 0 && peer && peer->active()) {
            cudaSetDevice(peer->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = mxfp4_ids[(size_t)(m.vram_slots + s0 + j)];
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (is_gguf) {
                            if (!gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_up_exps.weight", e, (int64_t)I * L,
                                                        dst, dst + eb.w1_packed, lerr) ||
                                !gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_down_exps.weight", e, (int64_t)L * I,
                                                        dst + eb.w1_packed + eb.w1_scale,
                                                        dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        } else {
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

#include "nc_mixers.inl"
#include "nc_moe_dispatch.inl"

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    const int* pipe_ids=nullptr;
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        uint64_t before=stats.cpu_expert_misses;
        if(gl.table && pipe_ids) {
            cudaMemcpy(gl.token_ids,pipe_ids,T*sizeof(int),cudaMemcpyHostToDevice);
            gather_emb<<<dim3((H+255)/256,T),256,0,gl.stream>>>(gl.table,gl.token_ids,gl.d_emb_in,H);
        } else if(gl.table) {
            std::vector<int> ids(T);
            for(int t=0;t<T;t++)ids[t]=tok_ids[t]>=0 && tok_ids[t]<cfg.vocab_size ? tok_ids[t]:0;
            cudaMemcpy(gl.token_ids,ids.data(),T*sizeof(int),cudaMemcpyHostToDevice);
            gather_emb<<<dim3((H+255)/256,T),256,0,gl.stream>>>(gl.table,gl.token_ids,gl.d_emb_in,H);
        } else if (T == 1) {
            int tid = (tok_ids[0] >= 0 && tok_ids[0] < cfg.vocab_size) ? tok_ids[0] : 0;
            cudaMemcpyAsync(gl.d_emb_in, tok_embeddings.get() + (size_t)tid * H, (size_t)H * 2, cudaMemcpyHostToDevice, gl.stream);
        } else {
            for (int t = 0; t < T; ++t) {
                int tid = (tok_ids[t] >= 0 && tok_ids[t] < cfg.vocab_size) ? tok_ids[t] : 0;
                std::memcpy(h_emb_stage + (size_t)t * H, tok_embeddings.get() + (size_t)tid * H, (size_t)H * 2);
            }
            cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        }

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        if (out_h == nullptr) {
            // Prefill / catch-up KV-only pass: only MTP's 1-layer DSA KV & indexer caches are needed!
            // Skipping discarded DSA attention + MoE/shared FFN saves ~2.3s @ 4K and ~6.1s @ 10K with bit-exact KV.
            run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T, /*kv_only=*/true);
            m.pos += T;
            return;
        }

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            begin_moe_routed(gl, m.moe, cfg, gl.d_shortcut, T, overlap_cpu, promote_thresh, stats, plan);
        }

        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            begin_moe_routed(gl, m.moe, cfg, gl.d_ffn_in, T, split_fast && overlap_cpu, promote_thresh, stats, plan);
        }
        finish_moe_routed(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, gl.d_routed_out, T, has_sc && overlap_cpu, stats, plan);
        stats.draft_misses+=stats.cpu_expert_misses-before;
        stats.draft_lookups+=T*cfg.num_experts_per_tok;
        ++stats.draft_calls;

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats);
    }

    // Flush lazily-queued SuffixDecoding tokens into MTP's 1-layer DSA KV cache in one batch.
    void flush_mtp_pending(GpuCtx& gl, const NcConfig& cfg, int max_ctx, int max_chunk,
                           bool overlap_cpu, NcStats& stats) {
        if (mtp_pending_toks.empty() || !mtp.loaded || !gl.d_mtp_pending_h) return;
        const int total = (int)mtp_pending_toks.size();
        const int H = cfg.dim;
        int done = 0;
        while (done < total && mtp.pos < max_ctx) {
            int n = std::min({total - done, max_ctx - mtp.pos, std::max(1, max_chunk)});
            run_mtp_batch(gl, cfg, mtp_pending_toks.data() + done,
                          gl.d_mtp_pending_h + (size_t)done * H,
                          n, nullptr, overlap_cpu, 0, stats);
            done += n;
        }
        mtp_pending_toks.clear();
    }
};

// One immutable snapshot for all devices, including concurrent TP rank loads.
// Resolve the inclusive range once; absent/disabled blocks allocate nothing.
struct NcEngine::Cvec {
    std::vector<std::vector<float>> rows;

    bool read(const NcEngineOpts& opts, const NcConfig& cfg, std::string& err) {
        if (opts.cvec_file.empty()) return true;
        if (!std::isfinite(opts.cvec_scale) || opts.cvec_first < 0 || opts.cvec_last < opts.cvec_first) {
            err = "invalid cvec scale or block range"; return false;
        }
        std::ifstream f(opts.cvec_file, std::ios::binary);
        if (!f) { err = "cannot open cvec file: " + opts.cvec_file; return false; }
        char magic[4];
        int32_t nb, dim, mr;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&nb), 4);
        f.read(reinterpret_cast<char*>(&dim), 4);
        f.read(reinterpret_cast<char*>(&mr), 4);
        if (!f || std::memcmp(magic, "NCV1", 4)) { err = "bad cvec header"; return false; }
        if (dim != cfg.dim || dim <= 0) { err = "cvec dim mismatch"; return false; }
        if (nb < 1 || nb > cfg.num_blocks() || mr < 1 || mr > NC_CVEC_MAX_RANK) {
            err = "bad cvec block count or maximum rank"; return false;
        }
        rows.resize(nb);
        int active = 0;
        for (int b = 0; b < nb; ++b) {
            int32_t rank;
            f.read(reinterpret_cast<char*>(&rank), 4);
            if (!f || rank < 0 || rank > mr) { err = "bad cvec block rank"; return false; }
            if (!rank) continue;
            auto& row = rows[b];
            row.resize(rank * (size_t(dim) + 1));
            f.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            if (!f) { err = "truncated cvec file"; return false; }
            for (int k = 0; k < rank; ++k) row[k] *= opts.cvec_scale;
            for (float x : row) if (!std::isfinite(x)) { err = "non-finite cvec value"; return false; }
            if (b < opts.cvec_first || b > opts.cvec_last || opts.cvec_scale == 0) row.clear();
            else ++active;
        }
        if (!opts.quiet)
            std::fprintf(stderr, "[nc] cvec: %d/%d active blocks, max rank %d, scale %.3f, layers %d..%d\n",
                         active, nb, mr, opts.cvec_scale, opts.cvec_first, std::min(nb - 1, opts.cvec_last));
        return true;
    }
};

#include "nc_tp4.cuh"

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    tp_.reset();
    if (!impl_) return;
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->host_pos) {
        cudaSetDevice(impl_->gpus.front().dev_id);
        for(int i=0;i<6;++i) if(impl_->steps[i]) {
            std::fprintf(stderr,"[wave] graph slot %d launches %llu\n",i,
                (unsigned long long)impl_->replays[i]);
            cudaGraphExecDestroy(impl_->steps[i]);
            impl_->steps[i]=nullptr; impl_->replays[i]=0;
        }
        cudaFreeHost(impl_->host_pos); impl_->host_pos=nullptr;
    }
    impl_->peer.free_all();
    for (auto& g : impl_->gpus) g.free_all();
    for(auto& b:impl_->blocks){
        if(b.moe.registered)cudaHostUnregister(b.moe.host_arena.get());
        if(b.moe.qtip_registered && b.moe.qtip_host_shadow)cudaHostUnregister(b.moe.qtip_host_shadow.get());
    }
    if(impl_->mtp.moe.registered)cudaHostUnregister(impl_->mtp.moe.host_arena.get());
    if(impl_->mtp.moe.qtip_registered && impl_->mtp.moe.qtip_host_shadow)cudaHostUnregister(impl_->mtp.moe.qtip_host_shadow.get());
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_embeddings.reset();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    cur_pos_ = 0;
}

bool NcEngine::load_local(const NcEngineOpts& opts,int rank,std::string& err,const Cvec* shared_cvec) {
    unload();
    opts_ = opts;
    opts_.resolve_freeze();
    const auto& q=opts.dense_quant;
    if (q != "bf16" && q != "q6gdp" && q != "q6trunk" && q != "q6all" &&
        q != "q4gdp" && q != "q4trunk" && q != "q4mix" && q != "q4all" &&
        q != "q4mix+" && q != "q4full") {
        err = "unknown --dense-quant '" + q + "' (expected bf16, q6gdp, q6trunk, q6all, q4gdp, q4trunk, q4mix, q4all, q4mix+, q4full)";
        return false;
    }
    impl_->low_bits=(q=="q6gdp"||q=="q6trunk"||q=="q6all")?6:
                    (q=="q4gdp"||q=="q4trunk"||q=="q4mix"||q=="q4all"||q=="q4mix+"||q=="q4full")?4:0;
    impl_->low_trunk=q=="q6trunk"||q=="q6all"||q=="q4trunk"||q=="q4mix"||q=="q4all"||q=="q4mix+"||q=="q4full";
    impl_->low_extra=q=="q4mix+"||q=="q4full";
    impl_->low_head=q=="q6all"||q=="q4all"||q=="q4mix"||q=="q4gdp"||q=="q4mix+"||q=="q4full";
    impl_->head_bits=(q=="q4mix"||q=="q4mix+"||q=="q4gdp")?6:(q=="q4all"||q=="q4full")?4:(q=="q6all")?6:0;
    impl_->low_count=0;
    impl_->low_bytes_saved=0;
    impl_->stage_min=opts.stage_min;
    impl_->stage_warm=opts_.stage_warm;
    impl_->cache_warm=opts_.cache_warm;
    impl_->cache_budget=opts_.cache_budget;
    impl_->admissions={};
    impl_->prefill=false;
    impl_->split_fast = rank<0 && opts.split_fast;
    if((opts.mtp_floor!=0 || opts.reclaim_prefill || opts.route_packet || opts.split_profile ||
        opts.split_segments || opts.draft_slots!=-1 || opts.last_slots!=-1) && !impl_->split_fast){
        err="split tuning requires --split-fast on split placement";return false;
    }
    if(!(opts.mtp_floor>=0 && opts.mtp_floor<=1) || opts.draft_slots < -1 || opts.draft_slots>512 ||
       opts.last_slots < -1 || opts.last_slots>512 ||
       ((opts.draft_slots>=0 || opts.mtp_floor>0) && !opts.load_mtp)){
        err="invalid MTP floor or split slot count (draft controls require MTP)";return false;
    }
    if(opts.reclaim_prefill && (!opts.tp_wy || opts.max_chunk<64 || opts_.stage_warm ||
        opts_.cache_budget || opts_.cache_warm ||
        (opts.stage_min && opts.stage_min<=4) || opts.vram_experts_cap_gib>=0)){
        err="reclaim needs WY, chunk >=64, static placement, no expert cap, staging off or >4";return false;
    }
    if((opts.split_segments || opts.split_profile || opts.reclaim_prefill) && opts.graphs){
        err="split profiling, segments and reclamation require full graphs off";return false;
    }
    impl_->early_cpu=opts.split_early_cpu;
    impl_->async_route=opts.async_route;
    impl_->fuse_ops=opts.fuse_ops;
    impl_->apto_steal=opts.apto_steal;
    impl_->apto_min_cold=std::max(6, opts.apto_min_cold);
    impl_->reclaim_prefill=opts.reclaim_prefill;
    if (opts.kv_quant != "bf16" && opts.kv_quant != "tq4") {
        err = "unknown --kv-quant '" + opts.kv_quant + "' (expected bf16 or tq4)";
        return false;
    }
    impl_->kv_tq4 = (opts.kv_quant == "tq4");
    impl_->quest_pages = opts.quest_pages;
    if (impl_->quest_pages && opts.graphs) {
        err = "--quest-pages 1 requires --graphs 0 (graph mode skips Quest page min/max updates)";
        return false;
    }
    if (impl_->kv_tq4 && cfg_.head_dim != 256) {
        err = "--kv-quant tq4 requires head_dim=256";
        return false;
    }
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
    if (opts.vram_reserve_gib < 2.5) {
        std::fprintf(stderr, "[nc] WARN: --vram-reserve-gb %.2f < 2.5 on Windows WDDM HIP may trigger VRAM paging cliff\n",
                     opts.vram_reserve_gib);
    }
#endif
    impl_->profile_split=opts.split_profile;
    impl_->reclaim=opts.reclaim_prefill;
    impl_->arena={};
    if (opts.stage_batch<1 || opts.stage_batch>48){
        err="stage batch must be in 1..48";return false;
    }
    if (opts.cache_warm<0 || opts.cache_warm>512 || opts.cache_budget<0 || opts.cache_budget>28 ||
        (opts_.cache_warm && !opts.stage_min) ||
        ((opts_.cache_warm || opts_.cache_budget) &&
         (!impl_->split_fast || opts.placement!="split" || opts.peer_device>=0 || opts_.stage_warm))) {
        err="live cache requires --placement split --split-fast, no peer or --stage-warm, "
            "--cache-budget 0..28 and --cache-warm 0..512 with --stage-min";
        return false;
    }
    if ((opts.split_early_cpu && (!impl_->split_fast || !opts.shortcut_overlap)) ||
        (opts.hint_sink && (!opts.split_early_cpu || opts.hint_ahead < 1 || opts.hint_ahead > 2))) {
        err="early CPU dispatch requires split-fast and shortcut overlap; hints require early CPU and horizon 1 or 2";
        return false;
    }
    if(impl_->low_bits && rank<0 && !impl_->split_fast){err="Q6 split requires --split-fast";return false;}
    impl_->profile.clear();
    if(impl_->trace.is_open()) impl_->trace.close();
    if(!opts.route_trace.empty()){
        impl_->trace.open(opts.route_trace);
        if(!impl_->trace){err="cannot open route trace";return false;}
    }
    if(!opts.expert_profile.empty()){
        std::ifstream f(opts.expert_profile);
        std::string key;
        while(f>>key){
            auto& counts=impl_->profile[key];
            if(!counts.empty()){err="duplicate expert profile layer";return false;}
            counts.resize(512);
            for(auto& x:counts)if(!(f>>x)){err="invalid expert profile";return false;}
        }
        if(!f.eof() || impl_->profile.empty()){err="missing expert profile";return false;}
    }
    if (!impl_->low_bits && q!="bf16" && q!="fp8" && q!="q8" && q!="head" && q!="fp8+q8" &&
        q!="fp8+head" && q!="q8+head" && q!="all" && q!="q8all") {
        err="unknown dense quant mode"; return false;
    }
    impl_->quant_a=q=="all" || q.find("fp8")!=std::string::npos;
    impl_->quant_b=impl_->low_bits || q=="all" || q.find("q8")!=std::string::npos;
    impl_->q8all=impl_->low_bits || q=="q8all";
    impl_->quant_c=impl_->q8all || q=="all" || q.find("head")!=std::string::npos;
    impl_->stable=opts.stable || opts.graphs || impl_->split_fast;
    impl_->capturing_step=false; impl_->verify_ready=false;
    impl_->q8_count=0; impl_->capacity=opts.max_ctx;
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = GgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!opts.trunk_override.empty()) {
            int n_ovr = 0;
            if (!impl_->gguf.add_override_shard(opts.trunk_override, n_ovr, err)) return false;
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] Trunk override: %d tensors overlaid from %s\n",
                             n_ovr, opts.trunk_override.c_str());
            }
        }
        cfg_ = impl_->gguf.cfg;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }

    if ((impl_->stable || q!="bf16") && (cfg_.dim!=3072 || cfg_.num_blocks()!=40 ||
        cfg_.num_experts!=512 || opts.peer_device>=0 || opts.max_chunk<4 || opts.max_chunk>4096)) {
        err="Wave 1 requires official Nano, no asymmetric peer and chunk 4..4096"; return false;
    }
    if(impl_->split_fast && (cfg_.expert_hidden_dim!=4096 || cfg_.expert_latent_dim!=768 ||
        cfg_.num_experts_per_tok!=10 || cfg_.n_heads!=16 || cfg_.head_dim!=256 ||
        cfg_.gdp_n_qk_heads!=24 || cfg_.gdp_n_v_heads!=24 || cfg_.gdp_num_householder!=3 ||
        cfg_.gdp_qk_head_dim!=128 || cfg_.gdp_v_head_dim!=64 || cfg_.n_kv_heads!=1 ||
        cfg_.vocab_size!=262144 || cfg_.hidden_dim!=12288 || cfg_.dsa_topk!=2048)){
        err="split-fast requires official Nano shapes";return false;
    }
    Cvec local_cvec;
    if (!shared_cvec && !local_cvec.read(opts, cfg_, err)) return false;
    const auto& cvec = shared_cvec ? *shared_cvec : local_cvec;
    impl_->rank=rank;
    impl_->replicated=rank>=0 && opts.tp_replicate_shared;
    impl_->partial=nullptr;
    if(rank>=0){
        if(!impl_->st.select_rank(rank,impl_->replicated,err))return false;
        cfg_.n_heads/=4;cfg_.gdp_n_qk_heads/=4;cfg_.gdp_n_v_heads/=4;
        cfg_.hidden_dim/=4;cfg_.expert_hidden_dim/=4;
    }
    if (impl_->stable) opts_.promote_thresh=0;
    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.assign((size_t)cfg_.num_experts,{});
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->sk_expert_count = 0;
    impl_->qtip_vram_en = false;
    impl_->qtip_cpu_en = false;
    if (opts.expert_quant != "mxfp4") {
        if (opts.expert_quant != "qtip3" && opts.expert_quant != "qtip3_vram_mxfp4_ram" && opts.expert_quant != "qtip3_hybrid" &&
            opts.expert_quant != "qtip2" && opts.expert_quant != "qtip2_vram_mxfp4_ram" && opts.expert_quant != "qtip2_hybrid") {
            err = "Unknown --expert-quant mode: " + opts.expert_quant +
                  " (expected mxfp4, qtip3_vram_mxfp4_ram, qtip3, qtip2_vram_mxfp4_ram, or qtip2)";
            return false;
        }
        if (opts.qtip_sidecar.empty()) {
            err = "--expert-quant " + opts.expert_quant + " requires --qtip-sidecar FILE";
            return false;
        }
        if (!impl_->qtip_sidecar.open(opts.qtip_sidecar, err)) return false;
        impl_->qtip_vram_en = true;
        impl_->qtip_cpu_en = (opts.expert_quant == "qtip3" || opts.expert_quant == "qtip2");
        if (!opts.quiet) {
            std::fprintf(stderr, "[nc] Phase 4 QTIP v%d: mode=%s sidecar=%s L=%u cb=%u layer_mask=0x%08x\n",
                         impl_->qtip_sidecar.format_version,
                         opts.expert_quant.c_str(), opts.qtip_sidecar.c_str(),
                         impl_->qtip_sidecar.hdr.trellis_L, impl_->qtip_sidecar.hdr.codebook_id,
                         impl_->qtip_sidecar.hdr.layer_mask);
        }
    }

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.slab_size=opts.stage_batch;
        if(impl_->split_fast && g.sm_version<80){err="split-fast requires Ampere+";return false;}
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.stream,rank>=0?cudaStreamNonBlocking:cudaStreamDefault));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        if (opts_.promote_thresh > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->eb.total()));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if(impl_->split_fast && n_gpus==3){
        // 9/10/9 trunk layers. Leave room for the optional tenth on the last device.
        placement_.block_start={0,14,27};
        placement_.block_end={14,27,n_blocks};
    } else if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = 21;
        placement_.block_start[1] = 21;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
    impl_->tok_embeddings.reset(new uint16_t[emb_elems]);
    if (impl_->is_gguf) {
        if (!impl_->gguf.read_bf16("token_embd.weight", impl_->tok_embeddings.get(), emb_elems, err)) return false;
    } else {
        if (!impl_->st.read_bf16("tok_embeddings.weight", impl_->tok_embeddings.get(), emb_elems, err)) return false;
    }

    const int Tmax = opts.max_chunk;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, std::max((size_t)Tmax * H * sizeof(uint16_t), size_t(opts.max_ctx)*sizeof(int))));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        if (!(g.d_idx_scores    = g.dev_alloc<float>((size_t)Tmax * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk      = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        if (opts.quest_pages) {
            if (!(g.d_quest_pages    = g.dev_alloc<int32_t>((size_t)Tmax * sm86::tq4::QUEST_KEEP_PAGES, err))) return false;
            if (!(g.d_quest_cand_ids = g.dev_alloc<int32_t>((size_t)Tmax * sm86::tq4::QUEST_CAND_TOKS, err))) return false;
        }
        if (!(g.d_attn_split_o  = g.dev_alloc<float>((size_t)(rank>=0?24:impl_->split_fast?6:Tmax) * cfg_.n_heads * 8 * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>((size_t)(rank>=0?24:impl_->split_fast?6:Tmax) * cfg_.n_heads * 8 * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * (impl_->replicated?4096:I), err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        size_t latent_words=size_t(Tmax)*L;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>(latent_words, err))) return false;
        if (impl_->stable && !(g.d_partial=g.dev_alloc<float>(size_t(Tmax)*K*L,err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if(rank>=0 || impl_->split_fast){
            if(rank>=0 && opts.tp_pack && impl_->q8all){
                g.packed=g.dev_alloc<int8_t>(GpuCtx::stride*int(GpuCtx::Slot::Count),err);
                if(!g.packed)return false;
                g.pack_relu=opts.tp_pack_relu&&!impl_->low_bits;
            }
            impl_->mx_q8=opts.tp_mx_q8<0 ? (rank>=0 && impl_->q8all) : opts.tp_mx_q8==1;
            impl_->local_wide=opts.tp_local;
            impl_->pp_bf16=opts.tp_pp_bf16; impl_->stripes=opts.tp_stripes;
            auto& mx=g.mx_work;
            mx.tiles=g.dev_alloc<sm86::mx::Tile>((Tmax*K+15)/16+511,err);
            mx.inter=g.d_moe_inter; mx.partial=g.d_partial;
            if(!mx.tiles)return false;
            if (impl_->qtip_vram_en) {
                g.qtip_work.tiles   = mx.tiles;
                g.qtip_work.inter   = g.d_moe_inter;
                g.qtip_work.partial = g.d_partial;
                if (!(g.qtip_work.lat_rot = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
                if (!(g.d_qtip_lut_bf16   = g.dev_alloc<uint16_t>(256, err))) return false;
                if (!(g.d_qtip_lut_q4_bf16= g.dev_alloc<uint16_t>(16, err))) return false;
                uint16_t h_lut_bf16[256];
                for (int li = 0; li < 256; ++li) {
                    h_lut_bf16[li] = GgufDir::f32_to_bf16(impl_->qtip_sidecar.lut[li]);
                }
                NC_CUDA_CHECK(cudaMemcpy(g.d_qtip_lut_bf16, h_lut_bf16, 256 * sizeof(uint16_t), cudaMemcpyHostToDevice));
                uint16_t h_lut_q4_bf16[16];
                for (int li = 0; li < 16; ++li) {
                    h_lut_q4_bf16[li] = GgufDir::f32_to_bf16(impl_->qtip_sidecar.lut_q4[li]);
                }
                NC_CUDA_CHECK(cudaMemcpy(g.d_qtip_lut_q4_bf16, h_lut_q4_bf16, 16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
                for (int bi = 0; bi < 2; ++bi) {
                    if (!(g.d_slab_qtip_slots[bi] = g.dev_alloc<QtipSlotDesc>(64, err))) return false;
                    NC_CUDA_CHECK(cudaHostAlloc(&g.h_slab_qtip_slots[bi], 64 * sizeof(QtipSlotDesc), cudaHostAllocDefault));
                }
            }
            if(impl_->mx_q8){
                int blocks=6*(L+K*I)/32;
                mx.q=g.dev_alloc<sm86::mx::Q8>(blocks,err);
                mx.scales=g.dev_alloc<float>(blocks,err);
                if(!mx.q||!mx.scales)return false;
            }
            const bool skip_wy_hip =
#if defined(__HIP_PLATFORM_AMD__)
                hip_gdp_prefill::prompt_enabled() && !opts.reclaim_prefill &&
                cfg_.gdp_n_v_heads == 24 && cfg_.gdp_qk_head_dim == 128 &&
                cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3;
#else
                false;
#endif
            if(opts.tp_wy && Tmax>=64 && !skip_wy_hip){
                g.wy_bytes=size_t((Tmax+31)/32)*cfg_.gdp_n_v_heads*sizeof(sm86::gdp::Block);
                g.arena_bytes=g.wy_bytes;
                if(opts.reclaim_prefill && opts.stage_min)g.arena_bytes+=2*g.slab_size*impl_->eb.total();
                g.wy_blocks=reinterpret_cast<sm86::gdp::Block*>(g.dev_alloc<uint8_t>(g.arena_bytes,err));
                if(!g.wy_blocks)return false;
                if(cublasCreate(&g.wy_handle)!=CUBLAS_STATUS_SUCCESS ||
                   cublasSetStream(g.wy_handle,g.stream)!=CUBLAS_STATUS_SUCCESS ||
                   cublasSetMathMode(g.wy_handle,CUBLAS_PEDANTIC_MATH)!=CUBLAS_STATUS_SUCCESS){
                    err="GDP WY handle setup failed";return false;
                }
            }
        }

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        if(impl_->stage_warm || impl_->cache_warm || impl_->cache_budget)
            NC_CUDA_CHECK(cudaMallocHost(&g.h_cache_map,512*sizeof(int)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, latent_words * sizeof(float)));
        NC_CUDA_CHECK(cudaHostAlloc(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float), cudaHostAllocMapped));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&g.d_latent_cpu_mapped, g.h_latent_cpu, 0));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        g.scratch=g.allocated;
        if(opts.split_profile){
            NC_CUDA_CHECK(cudaEventCreate(&g.hot_start));
            NC_CUDA_CHECK(cudaEventCreate(&g.hot_end));
        }
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.route_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_add_done_ev, cudaEventDisableTiming));

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (b < (int)cvec.rows.size() && !cvec.rows[b].empty()) {
            const auto& row = cvec.rows[b];
            auto* data = g.dev_alloc<float>(row.size(), err);
            if (!data) return false;
            NC_CUDA_CHECK(cudaMemcpy(data, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice));
            bw.d_cvec = data;
            bw.cvec_rank = int(row.size() / (H + 1));
        }
        if (impl_->is_gguf) {
            std::string bp = "blk." + std::to_string(b);
            if (!impl_->upload_bf16(g, bp + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn_gguf(g, bp, "attn", cfg_.wide_max_forget, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                const int hh = cfg_.gdp_num_householder;
                const int nh = cfg_.gdp_n_v_heads;
                const int nkh = cfg_.gdp_n_qk_heads;
                auto unpermute_uhd = [&](uint16_t* dst_buf, const uint16_t* src_buf, int d_per_head, int n_h, int row_width) {
                    const size_t block_elems = (size_t)d_per_head * (size_t)row_width;
                    for (int h = 0; h < n_h; ++h) {
                        for (int u = 0; u < hh; ++u) {
                            const size_t src_idx = ((size_t)u * n_h + h) * block_elems;
                            const size_t dst_idx = ((size_t)h * hh + u) * block_elems;
                            std::memcpy(dst_buf + dst_idx, src_buf + src_idx, block_elems * sizeof(uint16_t));
                        }
                    }
                };
                {
                    const int total_N = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()
                                      + cfg_.gdp_o_dim() + nh + nh * hh;
                    std::vector<uint16_t> buf((size_t)total_N * (size_t)H);
                    size_t off = 0;
                    auto load_row_chunk = [&](const std::string& tname, int nrows) -> bool {
                        if (!impl_->gguf.read_bf16(tname, buf.data() + off * (size_t)H, (size_t)nrows * (size_t)H, err)) return false;
                        off += (size_t)nrows;
                        return true;
                    };
                    auto load_unperm_chunk = [&](const std::string& tname, int nrows, int n_h, int d_per_h) -> bool {
                        std::vector<uint16_t> raw_u((size_t)nrows * (size_t)H);
                        if (!impl_->gguf.read_bf16(tname, raw_u.data(), (size_t)nrows * (size_t)H, err)) return false;
                        unpermute_uhd(buf.data() + off * (size_t)H, raw_u.data(), d_per_h, n_h, H);
                        off += (size_t)nrows;
                        return true;
                    };
                    if (!load_row_chunk(bp + ".attn_q.weight", cfg_.gdp_q_dim())) return false;
                    if (!load_unperm_chunk(bp + ".attn_k.weight", cfg_.gdp_k_dim(), nkh, cfg_.gdp_qk_head_dim)) return false;
                    if (!load_unperm_chunk(bp + ".attn_v.weight", cfg_.gdp_v_dim(), nh, cfg_.gdp_v_head_dim)) return false;
                    if (!load_row_chunk(bp + ".attn_gate.weight", cfg_.gdp_o_dim())) return false;
                    if (!load_row_chunk(bp + ".ssm_alpha.weight", nh)) return false;
                    if (!load_unperm_chunk(bp + ".ssm_beta.weight", nh * hh, nh, 1)) return false;

                    bw.gdp.w_fused_in = NcLinearWeight{};
                    bw.gdp.w_fused_in.tp = rank>=0;
                    bw.gdp.w_fused_in.N = total_N;
                    bw.gdp.w_fused_in.K = H;
                    bw.gdp.w_fused_in.is_fp8 = false;
                    const size_t n_elems = (size_t)total_N * (size_t)H;
                    g.max_linear_elems = std::max(g.max_linear_elems, n_elems);
                    g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + H));
                    if ((impl_->low_bits == 6 || impl_->low_bits == 4 || impl_->q8all) && (H % 32 == 0)) {
                        const int bits = (impl_->low_bits == 4 && (H % 64 == 0)) ? 4 : (impl_->low_bits == 6) ? 6 : 8;
                        bw.gdp.w_fused_in.bits = bits;
                        const size_t pbytes = (n_elems / 8) * bits;
                        bw.gdp.w_fused_in.q8 = g.dev_alloc<int8_t>(pbytes, err);
                        bw.gdp.w_fused_in.scale = g.dev_alloc<__half>(n_elems / 32, err);
                        if (!bw.gdp.w_fused_in.q8 || !bw.gdp.w_fused_in.scale) return false;
                        if (impl_->q8all) {
                            if (!g.act) g.act = g.dev_alloc<int8_t>(4 * 12288 * 9 / 8, err);
                            if (!g.act) return false;
                            bw.gdp.w_fused_in.act = g.act;
                        }
                        g.max_fp8_elems = std::max(g.max_fp8_elems, n_elems);
                        __nv_bfloat16* tmp_w = nullptr;
                        NC_CUDA_CHECK(cudaMalloc(&tmp_w, n_elems * 2));
                        NC_CUDA_CHECK(cudaMemcpy(tmp_w, buf.data(), n_elems * 2, cudaMemcpyHostToDevice));
                        if (bits == 6) {
                            sm86::nc_dense_pack_sm86(tmp_w, sm86::Q6_B32::from(bw.gdp.w_fused_in.q8, bw.gdp.w_fused_in.scale, (int)n_elems), (int)n_elems, g.stream);
                            impl_->low_count += 6;
                            impl_->low_bytes_saved += n_elems - pbytes;
                        } else if (bits == 4) {
                            sm86::nc_dense_pack_sm86(tmp_w, sm86::Q4_H64::from(bw.gdp.w_fused_in.q8, bw.gdp.w_fused_in.scale, (int)n_elems), (int)n_elems, g.stream);
                            impl_->low_count += 6;
                            impl_->low_bytes_saved += n_elems - pbytes;
                        } else {
                            pack_dense<<<((int)n_elems + 255) / 256, 256, 0, g.stream>>>(tmp_w, bw.gdp.w_fused_in.q8, bw.gdp.w_fused_in.scale, nullptr, nullptr, nullptr, (int)n_elems);
                            impl_->q8_count += 6;
                        }
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        cudaFree(tmp_w);
                    } else {
                        bw.gdp.w_fused_in.bf16 = g.dev_alloc<__nv_bfloat16>(n_elems, err);
                        if (!bw.gdp.w_fused_in.bf16) return false;
                        NC_CUDA_CHECK(cudaMemcpy(bw.gdp.w_fused_in.bf16, buf.data(), n_elems * 2, cudaMemcpyHostToDevice));
                    }
                    bw.gdp.has_fused_in = true;
                }
                const size_t dq4 = (size_t)cfg_.gdp_q_dim() * 4;
                const size_t dk4 = (size_t)cfg_.gdp_k_dim() * 4;
                const size_t dv4 = (size_t)cfg_.gdp_v_dim() * 4;
                std::vector<float> conv_f32(dq4 + dk4 + dv4);
                if (!impl_->gguf.read_f32(bp + ".ssm_conv1d.weight", conv_f32.data(), conv_f32.size(), err)) return false;
                auto upload_conv_slice = [&](size_t off, size_t cnt, int n_h, int d_per_h, bool unperm, __nv_bfloat16*& dst) -> bool {
                    dst = g.dev_alloc<__nv_bfloat16>(cnt, err);
                    if (!dst) return false;
                    std::vector<uint16_t> bf(cnt);
                    for (size_t i = 0; i < cnt; ++i) bf[i] = GgufDir::f32_to_bf16(conv_f32[off + i]);
                    if (unperm) {
                        std::vector<uint16_t> bf_unperm(cnt);
                        unpermute_uhd(bf_unperm.data(), bf.data(), d_per_h, n_h, 4);
                        NC_CUDA_CHECK(cudaMemcpy(dst, bf_unperm.data(), cnt * 2, cudaMemcpyHostToDevice));
                    } else {
                        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), cnt * 2, cudaMemcpyHostToDevice));
                    }
                    return true;
                };
                if (!upload_conv_slice(0, dq4, nkh, cfg_.gdp_qk_head_dim, false, bw.gdp.q_conv1d)) return false;
                if (!upload_conv_slice(dq4, dk4, nkh, cfg_.gdp_qk_head_dim, true, bw.gdp.k_conv1d)) return false;
                if (!upload_conv_slice(dq4 + dk4, dv4, nh, cfg_.gdp_v_head_dim, true, bw.gdp.v_conv1d)) return false;
                {
                    std::vector<float> a_neg(cfg_.gdp_n_v_heads);
                    if (!impl_->gguf.read_f32(bp + ".ssm_a.weight", a_neg.data(), cfg_.gdp_n_v_heads, err)) return false;
                    for (int h = 0; h < cfg_.gdp_n_v_heads; ++h) {
                        a_neg[(size_t)h] = std::log(std::max(1e-30f, -a_neg[(size_t)h]));
                    }
                    bw.gdp.A_log = g.dev_alloc<float>(cfg_.gdp_n_v_heads, err);
                    if (!bw.gdp.A_log) return false;
                    NC_CUDA_CHECK(cudaMemcpy(bw.gdp.A_log, a_neg.data(), (size_t)cfg_.gdp_n_v_heads * sizeof(float), cudaMemcpyHostToDevice));
                }
                if (!impl_->upload_f32(g, bp + ".ssm_dt.bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, bp + ".ssm_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, bp + ".attn_output.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp) {
#if defined(__HIP_PLATFORM_AMD__)
                    const bool use_zero_hist = impl_->split_fast && !opts.graphs && (rank < 0) &&
                        bw.gdp.has_fused_in && hip_gdp_prefill::zero_hist_enabled() &&
                        cfg_.gdp_n_v_heads == 24 && cfg_.gdp_qk_head_dim == 128 &&
                        cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3;
                    if (use_zero_hist) {
                        if (!(gs.ver_fused = g.dev_alloc<__nv_bfloat16>((size_t)6 * hip_gdp_prefill::FUSED_STRIDE, err))) return false;
                    } else
#endif
                    {
                        if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_q_dim() * 3, err))) return false;
                        if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_k_dim() * 3, err))) return false;
                        if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_v_dim() * 3, err))) return false;
                        if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)(rank>=0?6:4) * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                    }
                }
            } else {
                if (!impl_->load_dsa(g, bp, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (impl_->kv_tq4) {
                    if (!(dc.k_q4    = g.dev_alloc<uint32_t>((size_t)opts.max_ctx * 32, err))) return false;
                    if (!(dc.k_scale = g.dev_alloc<__half>((size_t)opts.max_ctx, err))) return false;
                    if (!(dc.v_q4    = g.dev_alloc<uint32_t>((size_t)opts.max_ctx * 32, err))) return false;
                    if (!(dc.v_scale = g.dev_alloc<__half>((size_t)opts.max_ctx, err))) return false;
                } else {
                    if (!(dc.k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                    if (!(dc.v_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                }
                if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
                if (impl_->quest_pages) {
                    const size_t n_pg = ((size_t)opts.max_ctx + sm86::tq4::QUEST_PAGE - 1) / sm86::tq4::QUEST_PAGE;
                    if (!(dc.idx_k_min = g.dev_alloc<__nv_bfloat16>(n_pg * cfg_.dsa_head_dim, err))) return false;
                    if (!(dc.idx_k_max = g.dev_alloc<__nv_bfloat16>(n_pg * cfg_.dsa_head_dim, err))) return false;
                }
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->upload_bf16(g, bp + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn_gguf(g, bp, "ffn", cfg_.wide_max_forget, bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, bp + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, bp + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->upload_bf16(g, bp + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn_gguf(g, bp, "ffn", cfg_.wide_max_forget, bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, bp, cfg_, true, bw.moe, err)) return false;
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, bw.gdp.has_fused_in, err)) return false;
                if (!bw.gdp.has_fused_in) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp) {
#if defined(__HIP_PLATFORM_AMD__)
                    const bool use_zero_hist = impl_->split_fast && !opts.graphs && (rank < 0) &&
                        bw.gdp.has_fused_in && hip_gdp_prefill::zero_hist_enabled() &&
                        cfg_.gdp_n_v_heads == 24 && cfg_.gdp_qk_head_dim == 128 &&
                        cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3;
                    if (use_zero_hist) {
                        if (!(gs.ver_fused = g.dev_alloc<__nv_bfloat16>((size_t)6 * hip_gdp_prefill::FUSED_STRIDE, err))) return false;
                    } else
#endif
                    {
                        if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_q_dim() * 3, err))) return false;
                        if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_k_dim() * 3, err))) return false;
                        if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_v_dim() * 3, err))) return false;
                        if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)(rank>=0?6:4) * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                    }
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (impl_->kv_tq4) {
                    if (!(dc.k_q4    = g.dev_alloc<uint32_t>((size_t)opts.max_ctx * 32, err))) return false;
                    if (!(dc.k_scale = g.dev_alloc<__half>((size_t)opts.max_ctx, err))) return false;
                    if (!(dc.v_q4    = g.dev_alloc<uint32_t>((size_t)opts.max_ctx * 32, err))) return false;
                    if (!(dc.v_scale = g.dev_alloc<__half>((size_t)opts.max_ctx, err))) return false;
                } else {
                    if (!(dc.k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                    if (!(dc.v_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                }
                if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
                if (impl_->quest_pages) {
                    const size_t n_pg = ((size_t)opts.max_ctx + sm86::tq4::QUEST_PAGE - 1) / sm86::tq4::QUEST_PAGE;
                    if (!(dc.idx_k_min = g.dev_alloc<__nv_bfloat16>(n_pg * cfg_.dsa_head_dim, err))) return false;
                    if (!(dc.idx_k_max = g.dev_alloc<__nv_bfloat16>(n_pg * cfg_.dsa_head_dim, err))) return false;
                }
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.dense_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
#if defined(__HIP_PLATFORM_AMD__)
        {
            std::vector<hip_gdp_prefill::GdpCommitDesc> h_descs;
            for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::GDP) continue;
                const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                if (gs.ver_fused != nullptr && gs.ssm_hist == nullptr) {
                    h_descs.push_back(hip_gdp_prefill::GdpCommitDesc{
                        gs.ver_fused, bw.gdp.q_conv1d, bw.gdp.k_conv1d, bw.gdp.v_conv1d,
                        bw.gdp.A_log, bw.gdp.dt_bias, gs.q_conv, gs.k_conv, gs.v_conv, gs.ssm
                    });
                }
            }
            if (!h_descs.empty()) {
                if (!(g.d_gdp_commit_descs = g.dev_alloc<hip_gdp_prefill::GdpCommitDesc>(h_descs.size(), err))) return false;
                NC_CUDA_CHECK(cudaMemcpy(g.d_gdp_commit_descs, h_descs.data(),
                                         h_descs.size() * sizeof(hip_gdp_prefill::GdpCommitDesc),
                                         cudaMemcpyHostToDevice));
                g.n_gdp_commit_descs = (int)h_descs.size();
            }
        }
#endif
        g.block_bytes=g.allocated-g.scratch;
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->upload_f32_inv_sigmoid(gl, "hc_head_read.weight", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "output_norm.weight", H, gl.d_final_norm_w, err)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
        }
        const bool build_draft_head = opts.load_mtp && opts.draft_vocab > 0 &&
                                      opts.draft_vocab < cfg_.vocab_size && rank < 0;
        if (build_draft_head) {
            int n_ja = 0, n_part = 0, n_asc = 0;
            gl.h_draft_to_vocab = build_ja_protected_draft_vocab(
                impl_->is_gguf ? impl_->gguf.tok_tokens : std::vector<std::string>{},
                cfg_.vocab_size, opts.draft_vocab, n_ja, n_part, n_asc);
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err,
                                      &gl.h_draft_to_vocab, &gl.draft_output_w)) return false;
            if (!opts.quiet) {
                const double sub_mib = (gl.draft_output_w.bits > 0)
                    ? ((double)gl.draft_output_w.N * H * gl.draft_output_w.bits / 8.0 + (double)gl.draft_output_w.N * H / 32.0 * 2.0) / (1024.0 * 1024.0)
                    : ((double)gl.draft_output_w.N * H * 2.0) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                    "[nc] FR-Spec draft_output_w: %d/%d rows (%.1f MiB, q%d, JA/CJK=%d partial=%d ASCII=%d)\n",
                    gl.draft_output_w.N, cfg_.vocab_size, sub_mib,
                    gl.draft_output_w.bits > 0 ? gl.draft_output_w.bits : 16, n_ja, n_part, n_asc);
            }
        } else {
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size/(rank>=0?4:1), H, gl.output_w, err)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (opts.load_mtp) {
            if (!(gl.d_mtp_pending_h = gl.dev_alloc<__nv_bfloat16>((size_t)GpuCtx::MTP_PENDING_MAX * H, err))) return false;
        }
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)4 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(6*33, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(6*33, err))) return false;
        gl.head_bytes=gl.allocated-gl.block_bytes-gl.scratch;

        const bool gguf_mtp = impl_->is_gguf && impl_->gguf.has_tensor("blk.40.nextn.eh_proj.weight");
        if (opts.load_mtp && cfg_.has_mtp && (gguf_mtp || (!impl_->is_gguf && impl_->st.find("mtp_linear.weight")))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (gguf_mtp) {
                if (!impl_->upload_bf16(gl, "blk.40.nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "blk.40.nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "blk.40.nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "blk.40.nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "blk.40.attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "blk.40", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "blk.40.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "blk.40", cfg_, false, m.moe, err)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (impl_->kv_tq4) {
                if (!(m.cache.k_q4    = gl.dev_alloc<uint32_t>((size_t)opts.max_ctx * 32, err))) return false;
                if (!(m.cache.k_scale = gl.dev_alloc<__half>((size_t)opts.max_ctx, err))) return false;
                if (!(m.cache.v_q4    = gl.dev_alloc<uint32_t>((size_t)opts.max_ctx * 32, err))) return false;
                if (!(m.cache.v_scale = gl.dev_alloc<__half>((size_t)opts.max_ctx, err))) return false;
            } else {
                if (!(m.cache.k_cache = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                if (!(m.cache.v_cache = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
            }
            if (!(m.cache.idx_k_cache = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
            if (impl_->quest_pages) {
                const size_t n_pg = ((size_t)opts.max_ctx + sm86::tq4::QUEST_PAGE - 1) / sm86::tq4::QUEST_PAGE;
                if (!(m.cache.idx_k_min = gl.dev_alloc<__nv_bfloat16>(n_pg * cfg_.dsa_head_dim, err))) return false;
                if (!(m.cache.idx_k_max = gl.dev_alloc<__nv_bfloat16>(n_pg * cfg_.dsa_head_dim, err))) return false;
            }
            if (!opts.quiet && (impl_->kv_tq4 || impl_->quest_pages)) {
                std::fprintf(stderr, "[nc] Phase 3 Long-Ctx: kv_quant=%s quest_pages=%d max_ctx=%d\n",
                             opts.kv_quant.c_str(), (int)impl_->quest_pages, opts.max_ctx);
            }
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            m.loaded = true;
            placement_.mtp_loaded = true;
            gl.draft_bytes=gl.allocated-gl.block_bytes-gl.scratch-gl.head_bytes;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8 dequant scratch (sm_80+ when FP8 present) OR Turing sm_75 FP16 TC prefill scratch
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        if (!g.has_bf16_tc) {
            need = g.max_linear_elems + (size_t)Tmax * g.max_linear_io;
        } else if (g.max_fp8_elems > 0) {
            need = g.max_fp8_elems;
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_bytes = need * sizeof(__nv_bfloat16);
        }
    }

    if (impl_->stable && impl_->sk_expert_count) {
        err="stable mode requires all MXFP4 experts"; return false;
    }
    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        p.sm_version = nc_device_sm_version(p.dev_id);
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));

        const size_t max_tasks = (size_t)Tmax * (size_t)K;
        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>(max_tasks * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>(max_tasks, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>(max_tasks, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>(max_tasks, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));

        NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_bf16, (size_t)Tmax * L * sizeof(__nv_bfloat16)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, max_tasks * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, max_tasks * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, max_tasks * sizeof(GpuExpertGroup)));

        // Portable mapped host memory accessible from BOTH Peer GPU and Primary GPU (zero-P2P WDDM safe!)
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out, (size_t)Tmax * L * sizeof(float),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer, (void*)p.h_latent_out, 0));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main, (void*)p.h_latent_out, 0));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        int n_moe_total = cfg_.num_moe_layers + (impl_->mtp.loaded ? 1 : 0);
        if (n_moe_total > 0) {
            peer_slots_per_layer = (int)(p_avail / ((size_t)n_moe_total * impl_->eb.total()));
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    if(opts.graphs){
        NC_CUDA_CHECK(cudaMallocHost(&impl_->host_pos,sizeof(int)));
        for(auto& g:impl_->gpus){
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(opts.split_pipe) NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.consumed,cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.handoff,cudaEventDisableTiming));
            if(!(g.live_pos=g.dev_alloc<int>(1,err)))return false;
        }
        for(int i=0;i<n_gpus;i++) for(int j=0;j<n_gpus;j++) if(i!=j){
            auto& a=impl_->gpus[i]; auto& b=impl_->gpus[j];
            NC_CUDA_CHECK(cudaSetDevice(a.dev_id));
            int can=0;
            NC_CUDA_CHECK(cudaDeviceCanAccessPeer(&can,a.dev_id,b.dev_id));
            if(can){
                auto rc=cudaDeviceEnablePeerAccess(b.dev_id,0);
                if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else if(rc!=cudaSuccess){can=0;cudaGetLastError();}
            }
            if(!can || !probe_direction(a.dev_id,b.dev_id,(unsigned*)a.d_streams,(unsigned*)b.d_streams)){
                std::fprintf(stderr,"[wave] P2P probe failed %d->%d, eager host bridge\n",i,j);
                opts_.graphs=false;
                impl_->p2p_ok=false;
                std::fill(impl_->p2p_pair.begin(),impl_->p2p_pair.end(),false);
            }
        }
    }
    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if(opts.stage_min){
            for(int i=0;i<2;i++){
                g.slab[i]=opts.reclaim_prefill ?
                    reinterpret_cast<uint8_t*>(g.wy_blocks)+g.wy_bytes+i*g.slab_size*impl_->eb.total() :
                    g.dev_alloc<uint8_t>(g.slab_size*impl_->eb.total(),err);
                if(!g.slab[i])return false;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ready[i],cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.used[i],cudaEventDisableTiming));
            }
        }
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<MoeLayerWeights*> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                auto* mp = &impl_->blocks[(size_t)b].moe;
                mp->moe_ordinal = impl_->blocks[(size_t)b].spec.moe_idx;
                gpu_moes.push_back(mp);
            }
        }
        int trunk=int(gpu_moes.size());
        bool has_draft=impl_->mtp.loaded && impl_->mtp.gpu_slot==gi;
        if(has_draft) {
            impl_->mtp.moe.moe_ordinal = cfg_.num_moe_layers; // 28
            gpu_moes.push_back(&impl_->mtp.moe);
        }
        for (auto* mp : gpu_moes) {
            if (impl_->qtip_vram_en && impl_->qtip_sidecar.has_layer(mp->moe_ordinal)) {
                mp->use_qtip_vram      = true;
                mp->use_qtip_cpu       = impl_->qtip_cpu_en;
                mp->use_qtip_v2        = (impl_->qtip_sidecar.format_version == 2);
                mp->qtip_lay           = QtipExpertLayout::make(I, L);
                mp->qtip_L_bits        = (int)impl_->qtip_sidecar.hdr.trellis_L;
                mp->qtip_codebook_id   = (int)impl_->qtip_sidecar.hdr.codebook_id;
                mp->d_qtip_lut_bf16    = g.d_qtip_lut_bf16;
                mp->d_qtip_lut_q4_bf16 = g.d_qtip_lut_q4_bf16;
                mp->h_qtip_lut_f32     = impl_->qtip_sidecar.lut;
                mp->h_qtip_lut_q4_f32  = impl_->qtip_sidecar.lut_q4;
                if (mp->use_qtip_v2) {
                    int t1_cnt = 0;
                    size_t t1_b = 0, t2_b = 0;
                    for (int e = 0; e < cfg_.num_experts; ++e) {
                        const auto& em = impl_->qtip_sidecar.expert_meta(mp->moe_ordinal, e);
                        if (em.flags & QTIP_EXP_FLAG_VRAM_PREFERRED) {
                            ++t1_cnt;
                            t1_b = std::max(t1_b, (size_t)em.byte_size);
                        } else {
                            t2_b = std::max(t2_b, (size_t)em.byte_size);
                        }
                    }
                    if (t1_cnt == 0 || t1_cnt == cfg_.num_experts) {
                        mp->qtip_tier1_count = 0;
                        size_t u_b = std::max(t1_b, t2_b);
                        mp->qtip_tier1_bytes = u_b;
                        mp->qtip_tier2_bytes = u_b;
                    } else {
                        mp->qtip_tier1_count = t1_cnt;
                        mp->qtip_tier1_bytes = t1_b;
                        mp->qtip_tier2_bytes = t2_b;
                    }
                }
            }
        }

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        int slots_per_layer = 0;
        bool separate=has_draft && opts.draft_slots>=0;
        if(separate){
            bool draft_spare=impl_->cache_budget && opts.draft_slots>0 && opts.draft_slots<cfg_.num_experts;
            size_t bytes=impl_->mtp.moe.vram_pool_bytes_for_slots(opts.draft_slots, impl_->eb, draft_spare);
            if(bytes>avail_b){err="not enough memory for draft slots";return false;}
            avail_b-=bytes;
        }
        int requested=gi==n_gpus-1 && opts.last_slots>=0 ? opts.last_slots : opts.fixed_slots;
        int uniform=int(gpu_moes.size())-int(separate);
        if (uniform) {
            int best_s = 0;
            for (int s = 1; s <= cfg_.num_experts; ++s) {
                const bool need_spare = impl_->cache_budget && (s < cfg_.num_experts);
                size_t tot_s = 0;
                for (int ui = 0; ui < uniform; ++ui) {
                    tot_s += gpu_moes[(size_t)ui]->vram_pool_bytes_for_slots(s, impl_->eb, need_spare);
                }
                if (tot_s <= avail_b) best_s = s;
                else break;
            }
            slots_per_layer = best_s;
        }
        if(requested>=0 && uniform){
            if (!impl_->stable || slots_per_layer<requested){
                err="fixed slots require stable mode; available on GPU "+std::to_string(gi)+": "+std::to_string(slots_per_layer); return false;
            }
            slots_per_layer=requested;
        }
        int extra=opts.reclaim_prefill ? SplitArena::extra(g.arena_bytes,impl_->eb.total(),trunk,slots_per_layer) : 0;
        int borrowed_layer=0;
        if(impl_->split_fast && !opts.quiet) {
            double prior_hit_pct = 0.0;
            if (slots_per_layer > 0 && slots_per_layer < cfg_.num_experts &&
                cfg_.num_experts == kNemoChonkPriorExperts && impl_->profile.empty()) {
                double tot_p = 0.0, top_p = 0.0;
                for (int l = 0; l < kNemoChonkPriorLayers; ++l) {
                    std::vector<uint16_t> w(kNemoChonkPriorExperts);
                    for (int e = 0; e < kNemoChonkPriorExperts; ++e) {
                        w[(size_t)e] = nemochonk_gguf_prior_u16(l, e);
                        tot_p += (double)w[(size_t)e];
                    }
                    std::nth_element(w.begin(), w.begin() + slots_per_layer, w.end(), std::greater<uint16_t>());
                    for (int s = 0; s < slots_per_layer; ++s) top_p += (double)w[(size_t)s];
                }
                if (tot_p > 0.0) prior_hit_pct = 100.0 * top_p / tot_p;
            }
            std::fprintf(stderr,
                "[split] gpu=%d trunk=%d fixed=%d decode=%d draft=%d reserve=%zu%s\n",gi,trunk,
                slots_per_layer,slots_per_layer+extra,has_draft?(separate?opts.draft_slots:slots_per_layer):0,reserve_b,
                prior_hit_pct > 0.0 ? (" prior=Strata28x512(est_hit=" + std::to_string((int)(prior_hit_pct + 0.5)) + "%)").c_str() : "");
        }
        if(rank>=0 && slots_per_layer!=512){err="TP4 requires 512 resident experts";return false;}
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto* mp : gpu_moes) {
            if(extra && mp!=&impl_->mtp.moe){
                mp->borrowed=reinterpret_cast<uint8_t*>(g.wy_blocks)+borrowed_layer++*extra*impl_->eb.total();
                mp->refill.resize(extra);
            }
            int resident=(separate && mp==&impl_->mtp.moe)?opts.draft_slots:slots_per_layer;
            if (!impl_->load_moe_experts_placed(g, *mp, cfg_, resident, opts_.promote_thresh, err,
                                                (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr,
                                                (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0)) {
                return false;
            }
            if(impl_->split_fast && mp->vram_slots<cfg_.num_experts){
                if ((opts.split_early_cpu || opts.route_packet) && !g.route_host) {
                    NC_CUDA_CHECK(cudaHostAlloc(&g.route_host, sizeof(sm86::ahead::Packet), cudaHostAllocMapped));
                    NC_CUDA_CHECK(cudaHostGetDevicePointer(&g.route_device, g.route_host, 0));
                }
                mp->device_map=g.dev_alloc<int>(cfg_.num_experts,err);
                if(!mp->device_map)return false;
                NC_CUDA_CHECK(cudaMemcpy(mp->device_map,mp->expert_to_slot.data(),
                    cfg_.num_experts*sizeof(int),cudaMemcpyHostToDevice));
                if(mp->borrowed){
                    mp->decode_slots=mp->expert_to_slot;
                    for(int j=0;j<extra;j++)mp->decode_slots[mp->refill[j]]=512+j;
                    mp->decode_map=g.dev_alloc<int>(cfg_.num_experts,err);
                    if(!mp->decode_map)return false;
                    NC_CUDA_CHECK(cudaMemcpy(mp->decode_map,mp->decode_slots.data(),
                                              cfg_.num_experts*sizeof(int),cudaMemcpyHostToDevice));
                }
            }
            if ((impl_->cache_budget && mp->adaptive) ||
                (opts_.promote_thresh > 0 && !mp->pinned_mxfp4_no_host)) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)(mp->use_qtip_v2 ? mp->qtip_vram_pool_bytes : (mp->slot_to_expert.size() * mp->vram_expert_bytes(impl_->eb))) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * impl_->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        if(opts.split_profile){
            int gdp=0,dsa=0;
            for(int b=placement_.block_start[gi];b<placement_.block_end[gi];b++)
                (impl_->blocks[b].spec.mixer==MixerKind::GDP ? gdp : dsa)++;
            size_t kv=size_t(opts.max_ctx)*(2*cfg_.head_dim+cfg_.dsa_head_dim)*2;
            size_t recurrent=size_t(gdp)*(6*cfg_.gdp_conv_dim()+4*cfg_.gdp_n_v_heads*cfg_.gdp_v_head_dim*cfg_.gdp_qk_head_dim);
            size_t history=opts.load_mtp ? recurrent*4 : 0;
#if defined(__HIP_PLATFORM_AMD__)
            if (g.n_gdp_commit_descs > 0) {
                history = (size_t)g.n_gdp_commit_descs * 6 * hip_gdp_prefill::FUSED_STRIDE * sizeof(__nv_bfloat16);
            }
#endif
            NC_CUDA_CHECK(cudaMemGetInfo(&free_b,&tot_b));
            std::fprintf(stderr,"[bytes] gpu=%d scratch=%zu wy=%zu slab=%zu blocks=%zu kv=%zu recurrent=%zu history=%zu head=%zu draft=%zu draft_kv=%zu allocated=%zu used=%zu free=%zu\n",
                gi,g.scratch,g.wy_bytes,opts.stage_min?2*g.slab_size*impl_->eb.total():size_t(0),
                g.block_bytes,dsa*kv,recurrent,history,g.head_bytes,g.draft_bytes,has_draft?kv:size_t(0),
                g.allocated,tot_b-free_b,free_b);
        }
    }
    if(opts_.graphs && total_vram_exp!=total_moe_exp){
        opts_.graphs=false;
        std::fprintf(stderr,"[wave] partial placement: eager fallback\n");
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    if(opts_.graphs){
        for(int i=0;i<n_gpus;i++) if(i==0 || (i==n_gpus-1 && impl_->mtp.loaded)){
            auto& g=impl_->gpus[i];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(!(g.table=g.dev_alloc<__nv_bfloat16>(emb_elems,err)) ||
               !(g.token_ids=g.dev_alloc<int>(Tmax,err)))return false;
            NC_CUDA_CHECK(cudaMemcpy(g.table,impl_->tok_embeddings.get(),emb_elems*2,cudaMemcpyHostToDevice));
        }
    }
    if (!impl_->is_gguf) {
        int expected_low=impl_->low_bits?224+64*int(impl_->low_trunk)+int(impl_->low_head):0;
        if(impl_->low_count!=expected_low){
            err="unexpected low-bit matrix count "+std::to_string(impl_->low_count);return false;
        }
        if (q!="bf16" && (impl_->fp8_linear_count!=(impl_->quant_a?104:0) ||
            impl_->q8_count+impl_->low_count!=(impl_->q8all?104+(impl_->mtp.loaded?13:0):0)+(impl_->quant_b?280:0)+(impl_->quant_c?1:0))) {
            err="unexpected packed matrix count"; return false;
        }
    }
    if (!opts.quiet && (impl_->stable || q!="bf16")) std::fprintf(stderr,"[wave] quant=%s q8=%d fp8=%d stable=%d\n",
        q.c_str(),impl_->q8_count,impl_->fp8_linear_count,int(impl_->stable));
    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads,impl_->stable,opts.cpu_q8);
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8_linears=%d | SK_experts=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->sk_expert_count, (int)impl_->p2p_ok,
                     (int)opts.shortcut_overlap, opts_.promote_thresh, (int)impl_->mtp.loaded);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, g.has_bf16_tc ? "BF16-TC" : "FP16-TC",
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    live_tokens_.clear();
    live_mtp_pos_ = 0;
    if(tp_){for(auto& e:tp_->ranks)e.reset_state();return;}
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->mtp_pending_toks.clear();
    impl_->suffix.clear();
    impl_->ema_hit_rate = 0.85f;
    impl_->apto_gpu_share = 0.25f;
    impl_->specter.reset();
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_checkpoint(const std::vector<int>& committed_tokens, NcStateCheckpoint& out, std::string& err) {
    if (tp_) { err = "prefix checkpoint not supported in TP4 mode"; return false; }
    if (cur_pos_ <= 0 || (int)committed_tokens.size() != cur_pos_) {
        err = "invalid checkpoint state/length mismatch";
        return false;
    }
    if (impl_->mtp.loaded && !impl_->mtp_pending_toks.empty()) {
        auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        impl_->flush_mtp_pending(gl, cfg_, opts_.max_ctx, opts_.max_chunk,
                                 impl_->split_fast && opts_.shortcut_overlap, stats_);
    }

    out = NcStateCheckpoint{};
    out.tokens = committed_tokens;
    out.pos = cur_pos_;
    out.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    out.kv_tq4 = impl_->kv_tq4;
    out.quest_pages = impl_->quest_pages;

    const size_t q_elems = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_elems = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_elems = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_elems = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

    out.gdp.resize((size_t)cfg_.num_gdp_layers);
    out.dsa.resize((size_t)cfg_.num_dsa_layers + (impl_->mtp.loaded ? 1u : 0u));

    auto save_dsa = [&](const DsaCache& dc, int len, NcStateCheckpoint::DsaLayerSnap& dst, cudaStream_t stream) -> bool {
        dst.len = len;
        dst.n_pages = (len > 0) ? ((len + sm86::tq4::QUEST_PAGE - 1) / sm86::tq4::QUEST_PAGE) : 0;
        if (len <= 0) return true;
        if (impl_->kv_tq4) {
            dst.k_q4.resize((size_t)len * 32);
            dst.v_q4.resize((size_t)len * 32);
            dst.k_scale.resize((size_t)len);
            dst.v_scale.resize((size_t)len);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_q4.data(), dc.k_q4, dst.k_q4.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_q4.data(), dc.v_q4, dst.v_q4.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_scale.data(), dc.k_scale, dst.k_scale.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_scale.data(), dc.v_scale, dst.v_scale.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        } else {
            dst.k_cache.resize((size_t)len * cfg_.head_dim);
            dst.v_cache.resize((size_t)len * cfg_.head_dim);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_cache.data(), dc.k_cache, dst.k_cache.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_cache.data(), dc.v_cache, dst.v_cache.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        dst.idx_k_cache.resize((size_t)len * cfg_.dsa_head_dim);
        NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_cache.data(), dc.idx_k_cache, dst.idx_k_cache.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        if (impl_->quest_pages && dc.idx_k_min && dc.idx_k_max && dst.n_pages > 0) {
            dst.idx_k_min.resize((size_t)dst.n_pages * cfg_.dsa_head_dim);
            dst.idx_k_max.resize((size_t)dst.n_pages * cfg_.dsa_head_dim);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_min.data(), dc.idx_k_min, dst.idx_k_min.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_max.data(), dc.idx_k_max, dst.idx_k_max.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        return true;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            auto& dst = out.gdp[(size_t)bw.spec.gdp_idx];
            dst.q_conv.resize(q_elems);
            dst.k_conv.resize(k_elems);
            dst.v_conv.resize(v_elems);
            dst.ssm.resize(s_elems);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.q_conv.data(), gs.q_conv, q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_conv.data(), gs.k_conv, k_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_conv.data(), gs.v_conv, v_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.ssm.data(), gs.ssm, s_elems * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            if (!save_dsa(impl_->dsa_caches[(size_t)bw.spec.dsa_idx], cur_pos_,
                          out.dsa[(size_t)bw.spec.dsa_idx], g.stream)) return false;
        }
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    out.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(out.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * sizeof(uint16_t), cudaMemcpyDeviceToHost, gl.stream));
    if (impl_->mtp.loaded) {
        auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
        if (!save_dsa(impl_->mtp.cache, impl_->mtp.pos, out.dsa.back(), gm.stream)) return false;
    }

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }
    live_tokens_ = committed_tokens;
    live_mtp_pos_ = out.mtp_pos;
    return true;
}

bool NcEngine::restore_checkpoint(const NcStateCheckpoint& cp, bool& kv_reused_in_vram, std::string& err) {
    kv_reused_in_vram = false;
    if (tp_) { err = "prefix checkpoint not supported in TP4 mode"; return false; }
    if (cp.pos <= 0 || cp.pos > opts_.max_ctx || (int)cp.tokens.size() != cp.pos ||
        cp.kv_tq4 != impl_->kv_tq4 || cp.quest_pages != impl_->quest_pages ||
        (int)cp.gdp.size() != cfg_.num_gdp_layers ||
        cp.dsa.size() != (size_t)cfg_.num_dsa_layers + (impl_->mtp.loaded ? 1u : 0u) ||
        (int)cp.saved_last_h.size() != cfg_.dim) {
        err = "incompatible checkpoint";
        return false;
    }

    // Fast path: if GPU VRAM already holds this exact prefix [0..cp.pos-1], skip uploading KV tensors.
    const bool vram_kv_intact =
        (int)live_tokens_.size() >= cp.pos &&
        std::memcmp(live_tokens_.data(), cp.tokens.data(), (size_t)cp.pos * sizeof(int)) == 0 &&
        (!impl_->mtp.loaded || live_mtp_pos_ >= cp.mtp_pos);
    kv_reused_in_vram = vram_kv_intact;

    const size_t q_elems = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_elems = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_elems = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_elems = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

    auto restore_dsa = [&](DsaCache& dc, const NcStateCheckpoint::DsaLayerSnap& src, cudaStream_t stream) -> bool {
        if (src.len <= 0) return true;
        if (!vram_kv_intact) {
            if (impl_->kv_tq4) {
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_q4, src.k_q4.data(), src.k_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_q4, src.v_q4.data(), src.v_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_scale, src.k_scale.data(), src.k_scale.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_scale, src.v_scale.data(), src.v_scale.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_cache, src.k_cache.data(), src.k_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_cache, src.v_cache.data(), src.v_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_cache, src.idx_k_cache.data(), src.idx_k_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        }
        // Always restore Quest page envelopes (last partial page may have been widened by later tokens).
        if (impl_->quest_pages && dc.idx_k_min && dc.idx_k_max && !src.idx_k_min.empty()) {
            NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_min, src.idx_k_min.data(), src.idx_k_min.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_max, src.idx_k_max.data(), src.idx_k_max.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        }
        return true;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& src = cp.gdp[(size_t)bw.spec.gdp_idx];
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.q_conv, src.q_conv.data(), q_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.k_conv, src.k_conv.data(), k_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.v_conv, src.v_conv.data(), v_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.ssm, src.ssm.data(), s_elems * sizeof(float), cudaMemcpyHostToDevice, g.stream));
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            if (!restore_dsa(impl_->dsa_caches[(size_t)bw.spec.dsa_idx],
                             cp.dsa[(size_t)bw.spec.dsa_idx], g.stream)) return false;
        }
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_saved_last_h, cp.saved_last_h.data(),
                                  (size_t)cfg_.dim * sizeof(uint16_t), cudaMemcpyHostToDevice, gl.stream));
    if (impl_->mtp.loaded) {
        auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
        if (!restore_dsa(impl_->mtp.cache, cp.dsa.back(), gm.stream)) return false;
        impl_->mtp.pos = cp.mtp_pos;
    }

    cur_pos_ = cp.pos;
    live_tokens_ = cp.tokens;
    live_mtp_pos_ = cp.mtp_pos;
    impl_->mtp_pending_toks.clear();
    impl_->suffix.clear();
    if (opts_.suffix_draft) impl_->suffix.append(cp.tokens.data(), (int)cp.tokens.size());
    impl_->specter.reset();

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }
    return true;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    if (T <= 0) return true;
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    if(tp_)return tp_->forward(*this,token_ids,T,0,nullptr,need_full_logits?out_last_logits:nullptr,out_greedy_id,err);
    if (!impl_->record_gdp_hist && !impl_->mtp_pending_toks.empty() && impl_->mtp.loaded) {
        auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        impl_->flush_mtp_pending(gl, cfg_, opts_.max_ctx, opts_.max_chunk,
                                 impl_->split_fast && opts_.shortcut_overlap, stats_);
    }
    if(!impl_->phase(T,stats_,err))return false;
    impl_->prefill=T>4;
    if(impl_->prefill && impl_->cache_warm){
        for(auto& b:impl_->blocks) if(b.moe.adaptive)b.moe.adaptive->prompt.fill(0);
        if(impl_->mtp.moe.adaptive)impl_->mtp.moe.adaptive->prompt.fill(0);
    }
    if(!impl_->prefill && !impl_->record_gdp_hist && impl_->cache_budget)
        impl_->admissions.begin(impl_->cache_budget);
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    const bool pipe = opts_.split_pipe && opts_.graphs && !do_dump && T>opts_.max_chunk;
    // Keep all asynchronous token transfers immutable until the last stage drains.
    int* prompt = reinterpret_cast<int*>(impl_->h_emb_stage);
    if(pipe)for(int i=0;i<T;i++)prompt[i]=token_ids[i]>=0 && token_ids[i]<cfg_.vocab_size ? token_ids[i]:0;
    int done = 0;

#if defined(__HIP_PLATFORM_AMD__)
    // Phase 5: Layer-First Macro-Chunking for single-GPU staged prefill (amortizes PCIe 3.0 cold-expert H2D 4-16x!)
    static const int env_lf_enable = []() {
        const char* e = std::getenv("STRATA_LAYER_FIRST");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    static const int env_macro_cap = []() {
        const char* e = std::getenv("STRATA_MACRO_CHUNK");
        int v = e ? std::atoi(e) : 16384;
        return std::max(512, std::min(16384, v));
    }();
    const bool use_layer_first =
        env_lf_enable != 0 &&
        T > opts_.max_chunk &&
        impl_->gpus.size() == 1 &&
        impl_->split_fast && impl_->stage_min > 0 &&
        !opts_.graphs && !do_dump && !impl_->record_gdp_hist && !opts_.hint_sink &&
        !impl_->trace.is_open() &&
        hip_wmma::wmma_enabled() &&
        impl_->gpus[0].d_fp8_deq != nullptr && impl_->gpus[0].fp8_deq_bytes >= (32u << 20);

    if (use_layer_first) {
        auto& g = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int L = cfg_.expert_latent_dim;
        const int I = cfg_.expert_hidden_dim;
        const int K = cfg_.num_experts_per_tok;
        const int S = opts_.max_chunk;
        const int b0 = placement_.block_start[0];
        const int b1 = placement_.block_end[0];

        std::vector<int> moe_blocks;
        for (int b = b0; b < b1; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE &&
                impl_->blocks[(size_t)b].moe.device_map != nullptr &&
                (!impl_->blocks[(size_t)b].moe.use_qtip_vram || impl_->blocks[(size_t)b].moe.qtip_host_shadow)) {
                moe_blocks.push_back(b);
            }
        }

        // Determine largest safe macro-chunk size fitting in g.fp8_deq_bytes with zero extra VRAM
        bool all_qtip_vram = !moe_blocks.empty();
        for (int b : moe_blocks) {
            if (!impl_->blocks[(size_t)b].moe.use_qtip_vram) { all_qtip_vram = false; break; }
        }
        const size_t max_batch_pairs = (size_t)S * K;
        const size_t fixed_wmma_bytes = all_qtip_vram
            ? (size_t)1024
            : ((size_t)max_batch_pairs * (size_t)I +
               (size_t)max_batch_pairs * (size_t)(I / 128) * sizeof(float) + 1024);
        int macro_cap = std::min(T, env_macro_cap);
        while (macro_cap > S) {
            const size_t tok_bytes =
                (size_t)macro_cap * L * (2 + 2 + 4) +
                hip_wmma::DeviceWorkBuf::meta_ints_needed((int)max_batch_pairs, macro_cap) * sizeof(int) + 4096;
            if (fixed_wmma_bytes + tok_bytes <= g.fp8_deq_bytes) break;
            macro_cap = std::max(S, macro_cap - S);
        }
        bool host_macro_ok = false;
        while (macro_cap > S && !moe_blocks.empty()) {
            if (impl_->ensure_macro_host_bufs(macro_cap, R, H, L)) { host_macro_ok = true; break; }
            macro_cap = std::max(S, macro_cap / 2);
        }

        if (macro_cap > S && host_macro_ok) {
            auto run_non_moe_block = [&](int b, int pos_sub, int T_c) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                const bool fuse_af = opts_.fuse_ops && bw.cvec_rank == 0 && (spec.ffn == FfnKind::DENSE);
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed, T_c, H, R, cfg_.norm_eps, g.stream);
                if (spec.mixer == MixerKind::GDP) {
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, T_c);
                } else {
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, pos_sub, T_c);
                }
                if (fuse_af) {
                    nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                               bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                               cfg_.wide_max_forget,
                                               bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                               T_c, H, R, cfg_.norm_eps, g.stream);
                } else {
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T_c, H, R, g.stream);
                    bw.project_streams(g.d_streams, T_c, H, R, g.stream);
                }
                if (spec.ffn == FfnKind::DENSE) {
                    if (!fuse_af) {
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in, T_c, H, R, cfg_.norm_eps, g.stream);
                    }
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T_c, g.d_fp8_deq, g.stream);
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T_c * cfg_.hidden_dim, cfg_.clamp_scale, g.stream);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_c, g.d_fp8_deq, g.stream);
                    nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, T_c, H, R, g.stream);
                    bw.project_streams(g.d_streams, T_c, H, R, g.stream);
                }
            };

            auto run_moe_pre_and_mixer = [&](int b, int sub_off, int pos_sub, int T_c, bool save_streams = true) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                auto& m = bw.moe;
                // 1. Shortcut router + down_proj on pre-mixer d_streams
                nc_wide_read_rmsnorm(g.d_streams, m.d_shortcut_read_logit,
                                     m.shortcut_pre_norm, g.d_shortcut, T_c, H, R, cfg_.norm_eps, g.stream);
                nc_linear_f32(g.cublas, g.d_shortcut, m.gate, g.d_router_logits, T_c, g.d_fp8_deq, g.stream);
                nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                                   T_c, cfg_.num_experts, K, cfg_.routed_scale, cfg_.router_bias_in_score_space, g.stream);
                nc_linear(g.cublas, g.d_shortcut, m.down_proj, g.d_latent_in, T_c, g.d_fp8_deq, g.stream);
                cudaMemcpyAsync(impl_->h_macro_topk_ids + (size_t)sub_off * K, g.d_topk_ids,
                                (size_t)T_c * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(impl_->h_macro_topk_wts + (size_t)sub_off * K, g.d_topk_wts,
                                (size_t)T_c * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(impl_->h_macro_latent_in + (size_t)sub_off * L, g.d_latent_in,
                                (size_t)T_c * L * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream);
                // 2. Mixer (GDP or DSA) + wide_write
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed, T_c, H, R, cfg_.norm_eps, g.stream);
                if (spec.mixer == MixerKind::GDP) {
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, T_c);
                } else {
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, pos_sub, T_c);
                }
                nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                              bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_c, H, R, g.stream);
                bw.project_streams(g.d_streams, T_c, H, R, g.stream);
                // 3. Save post-mixer streams to pinned host RAM (unless overlapped on copy_stream by caller)
                if (save_streams) {
                    cudaMemcpyAsync(impl_->h_macro_streams + (size_t)sub_off * R * H, g.d_streams,
                                    (size_t)T_c * R * H * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                }
            };

            double prof_s0_ms = 0.0, prof_moe_ms = 0.0, prof_sub_ms = 0.0, prof_mtp_ms = 0.0;
            using LfClock = std::chrono::steady_clock;
            auto lf_now = [&]() { return opts_.split_profile ? LfClock::now() : LfClock::time_point{}; };
            auto lf_ms = [](LfClock::time_point t0) {
                return std::chrono::duration<double, std::milli>(LfClock::now() - t0).count();
            };

            while (done < T) {
                const int M_tok = std::min(T - done, macro_cap);
                const int K_sub = (M_tok + S - 1) / S;
                const int pos_base = cur_pos_;
                const bool is_last_macro = (done + M_tok == T);

                // Stage 0: Embed -> blocks [b0 .. moe_blocks[0]-1] -> moe_blocks[0] pre-MoE + mixer
                auto t_s0 = lf_now();
                const int first_mb = moe_blocks[0];
                for (int c = 0; c < K_sub; ++c) {
                    const int sub_off = c * S;
                    const int T_c = std::min(S, M_tok - sub_off);
                    for (int t = 0; t < T_c; ++t) {
                        int tid = token_ids[done + sub_off + t];
                        if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
                        std::memcpy(impl_->h_emb_stage + (size_t)t * H,
                                    impl_->tok_embeddings.get() + (size_t)tid * H, (size_t)H * 2);
                    }
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in, impl_->h_emb_stage,
                                                  (size_t)T_c * H * 2, cudaMemcpyHostToDevice, g.stream));
                    nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, T_c, H, R, g.stream);
                    for (int b = b0; b < first_mb; ++b) {
                        run_non_moe_block(b, pos_base + sub_off, T_c);
                    }
                    run_moe_pre_and_mixer(first_mb, sub_off, pos_base + sub_off, T_c);
                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                }
                if (opts_.split_profile) prof_s0_ms += lf_ms(t_s0);

                // Stage k: For each MoE block, execute ONE macro MoE pass, then finish + advance to next MoE block
                for (size_t mi = 0; mi < moe_blocks.size(); ++mi) {
                    auto t_moe = lf_now();
                    const int mb = moe_blocks[mi];
                    auto& bw = impl_->blocks[(size_t)mb];
                    auto& m = bw.moe;

                    // Poll any pending async promo & synchronize stream before non-decode pool steps (#11187)
                    if (m.promo_ev != nullptr && (m.promo_in_flight || (m.adaptive && m.adaptive->pending >= 0))) {
                        NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, m.promo_ev, 0));
                    }
                    if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
                        m.expert_to_slot[(size_t)m.promo_cand] = m.promo_slot;
                        m.slot_to_expert[(size_t)m.promo_slot] = m.promo_cand;
                        m.slot_last_use[(size_t)m.promo_slot]  = ++m.lru_clock;
                        m.promo_in_flight = false;
                        m.promo_cand = -1;
                        m.promo_slot = -1;
                    }
                    bool changed = false;
                    if (auto* policy = m.adaptive.get()) {
                        if (policy->poll(m.promo_ev, m.expert_to_slot, m.slot_to_expert)) {
                            changed = true;
                            ++stats_.lru_promotions;
                            ++stats_.cache_commits;
                        }
                        if (impl_->cache_warm) {
                            policy->observe(impl_->h_macro_topk_ids, M_tok * K, M_tok, true);
                        }
                    }

                    stats_.total_expert_lookups += (uint64_t)M_tok * K;
                    stats_.vram_expert_hits += (uint64_t)M_tok * K;

                    // Carve d_macro_latent_in + d_macro_latent_accum + wmma scratch out of g.d_fp8_deq (idle during MoE!)
                    uint8_t* base_p = reinterpret_cast<uint8_t*>(g.d_fp8_deq);
                    const size_t align256 = 256;
                    size_t off = 0;
                    auto* d_mac_in = reinterpret_cast<__nv_bfloat16*>(base_p + off);
                    off += (((size_t)M_tok * L * sizeof(__nv_bfloat16) + align256 - 1) & ~(align256 - 1));
                    auto* d_mac_acc = reinterpret_cast<float*>(base_p + off);
                    off += (((size_t)M_tok * L * sizeof(float) + align256 - 1) & ~(align256 - 1));

                    NC_CUDA_CHECK(cudaMemcpyAsync(d_mac_in, impl_->h_macro_latent_in,
                                                  (size_t)M_tok * L * sizeof(__nv_bfloat16),
                                                  cudaMemcpyHostToDevice, g.stream));
                    if (!impl_->run_wmma_moe_macro(g, m, cfg_, d_mac_in, d_mac_acc,
                                                   impl_->h_macro_topk_ids, impl_->h_macro_topk_wts,
                                                   M_tok, (int)max_batch_pairs,
                                                   base_p + off, g.fp8_deq_bytes - off,
                                                   stats_, changed)) {
                        err = "Phase 5 run_wmma_moe_macro failed";
                        return false;
                    }
                    NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_macro_latent_accum, d_mac_acc,
                                                  (size_t)M_tok * L * sizeof(float),
                                                  cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    if (opts_.split_profile) prof_moe_ms += lf_ms(t_moe);

                    // Sub-chunk sweep: finish MoE block mb -> run intermediate non-MoE blocks -> next MoE pre+mixer (or final norm)
                    auto t_sub = lf_now();
                    double mtp_this_macro = 0.0;
                    const bool has_next_moe = (mi + 1 < moe_blocks.size());
                    const int next_mb = has_next_moe ? moe_blocks[mi + 1] : b1;
                    static const bool s_streams_overlap = []() {
                        const char* e = std::getenv("STRATA_HIP_STREAMS_OVERLAP");
                        return !(e && e[0] == '0');
                    }();
                    const size_t stream_sub_bytes = (size_t)S * R * H * sizeof(float);
                    const bool overlap_streams = s_streams_overlap && has_next_moe && K_sub > 1 &&
                                                 g.copy_stream != nullptr && g.slab[0] != nullptr &&
                                                 g.ready[0] != nullptr && g.used[0] != nullptr &&
                                                 (size_t)g.slab_size * impl_->eb.total() >= stream_sub_bytes;
                    float* const orig_d_streams = g.d_streams;
                    float* sbuf[2] = { orig_d_streams, reinterpret_cast<float*>(g.slab[0]) };
                    if (overlap_streams) {
                        const int T_0 = std::min(S, M_tok);
                        NC_CUDA_CHECK(cudaMemcpyAsync(sbuf[0], impl_->h_macro_streams,
                                                      (size_t)T_0 * R * H * sizeof(float),
                                                      cudaMemcpyHostToDevice, g.copy_stream));
                        NC_CUDA_CHECK(cudaEventRecord(g.ready[0], g.copy_stream));
                    }
                    for (int c = 0; c < K_sub; ++c) {
                        const int sub_off = c * S;
                        const int T_c = std::min(S, M_tok - sub_off);
                        const bool is_last_sub = (c + 1 == K_sub);
                        if (overlap_streams) {
                            const int sb = c & 1;
                            if (c + 1 < K_sub) {
                                const int nb = (c + 1) & 1;
                                const int next_off = (c + 1) * S;
                                const int T_next = std::min(S, M_tok - next_off);
                                NC_CUDA_CHECK(cudaMemcpyAsync(sbuf[nb], impl_->h_macro_streams + (size_t)next_off * R * H,
                                                              (size_t)T_next * R * H * sizeof(float),
                                                              cudaMemcpyHostToDevice, g.copy_stream));
                                NC_CUDA_CHECK(cudaEventRecord(g.ready[nb], g.copy_stream));
                            }
                            NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ready[sb], 0));
                            g.d_streams = sbuf[sb];
                        } else {
                            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_macro_streams + (size_t)sub_off * R * H,
                                                          (size_t)T_c * R * H * sizeof(float),
                                                          cudaMemcpyHostToDevice, g.stream));
                        }
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_latent_accum, impl_->h_macro_latent_accum + (size_t)sub_off * L,
                                                      (size_t)T_c * L * sizeof(float),
                                                      cudaMemcpyHostToDevice, g.stream));
                        // Shared FFN + Routed up_proj + wide_write
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in, T_c, H, R, cfg_.norm_eps, g.stream);
                        nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, T_c, g.d_fp8_deq, g.stream);
                        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T_c * I, cfg_.clamp_scale, g.stream);
                        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, T_c, g.d_fp8_deq, g.stream);
                        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T_c, L, cfg_.norm_eps, g.stream);
                        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, g.d_routed_out, T_c, g.d_fp8_deq, g.stream);
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, T_c, H, R, g.stream);
                        bw.project_streams(g.d_streams, T_c, H, R, g.stream);

                        for (int bb = mb + 1; bb < next_mb; ++bb) {
                            run_non_moe_block(bb, pos_base + sub_off, T_c);
                        }

                        if (has_next_moe) {
                            run_moe_pre_and_mixer(next_mb, sub_off, pos_base + sub_off, T_c, !overlap_streams);
                            if (overlap_streams) {
                                const int sb = c & 1;
                                NC_CUDA_CHECK(cudaEventRecord(g.used[sb], g.stream));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.used[sb], 0));
                                NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_macro_streams + (size_t)sub_off * R * H, sbuf[sb],
                                                              (size_t)T_c * R * H * sizeof(float),
                                                              cudaMemcpyDeviceToHost, g.copy_stream));
                            }
                        } else {
                            nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit,
                                                 g.d_final_norm_w, g.d_final_h,
                                                 T_c, H, R, cfg_.norm_eps, g.stream);
                            const int tok_global = done + sub_off;
                            auto t_mtp = lf_now();
                            if (impl_->mtp.loaded && (T > 1 || (cur_pos_ > 0 && impl_->mtp.pos == cur_pos_ - 1))) {
                                const bool need_boundary = (tok_global > 0) || (cur_pos_ > 0 && impl_->mtp.pos == cur_pos_ - 1);
                                if (need_boundary && impl_->mtp.pos < opts_.max_ctx) {
                                    impl_->run_mtp_step(g, cfg_, token_ids[tok_global], g.d_saved_last_h,
                                                        nullptr, opts_.shortcut_overlap, 0, stats_);
                                }
                                int mtp_batch = std::min(T_c - 1, opts_.max_ctx - impl_->mtp.pos);
                                if (mtp_batch > 0) {
                                    impl_->run_mtp_batch(g, cfg_, token_ids + tok_global + 1, g.d_final_h,
                                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                                }
                            }
                            if (opts_.split_profile) {
                                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                                double d_mtp = lf_ms(t_mtp);
                                prof_mtp_ms += d_mtp;
                                mtp_this_macro += d_mtp;
                            }
                            const __nv_bfloat16* last_h = g.d_final_h + (size_t)(T_c - 1) * H;
                            cudaMemcpyAsync(g.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, g.stream);
                            cur_pos_ += T_c;

                            if (is_last_macro && is_last_sub) {
                                if (need_full_logits || out_greedy_id != nullptr) {
                                    nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream);
                                }
                                if (need_full_logits && out_last_logits) {
                                    out_last_logits->resize((size_t)cfg_.vocab_size);
                                    NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), g.d_logits,
                                                                  (size_t)cfg_.vocab_size * sizeof(float),
                                                                  cudaMemcpyDeviceToHost, g.stream));
                                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                                    if (out_greedy_id) {
                                        int best = 0;
                                        float bv = (*out_last_logits)[0];
                                        for (int vi = 1; vi < cfg_.vocab_size; ++vi) {
                                            if ((*out_last_logits)[(size_t)vi] > bv) { bv = (*out_last_logits)[(size_t)vi]; best = vi; }
                                        }
                                        *out_greedy_id = best;
                                    }
                                } else if (out_greedy_id) {
                                    nc_argmax_f32(g.d_logits, cfg_.vocab_size, g.d_argmax_id, g.d_argmax_val, g.stream);
                                    NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, g.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
                                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                                } else {
                                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                                }
                            } else {
                                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                            }
                        }
                    }
                    g.d_streams = orig_d_streams;
                    if (overlap_streams) {
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
                    }
                    if (has_next_moe) {
                        // Single sync per layer after ALL K_sub sub-chunks complete (eliminates K_sub-1 WDDM stalls!)
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    }
                    if (opts_.split_profile) prof_sub_ms += lf_ms(t_sub) - mtp_this_macro;
                }
                done += M_tok;
            }
            if (opts_.split_profile) {
                std::fprintf(stderr, "[lf-profile] T=%d macro_cap=%d stage0=%.1fms moe_wmma=%.1fms subchunk=%.1fms mtp=%.1fms\n",
                             T, macro_cap, prof_s0_ms, prof_moe_ms, prof_sub_ms, prof_mtp_ms);
            }
            live_tokens_.insert(live_tokens_.end(), token_ids, token_ids + T);
            if (impl_->mtp.loaded) live_mtp_pos_ = impl_->mtp.pos;
            if (opts_.suffix_draft) impl_->suffix.append(token_ids, T);
            return true;
        }
    }
#endif

    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        auto& g0=impl_->gpus.front();
        auto& gl=impl_->gpus.back();
        bool verify=impl_->record_gdp_hist && T==4;
        // A one-row adaptive verifier records GDP history and must not
        // replay the ordinary one-row graph (which also updates draft state).
        bool graph=opts_.graphs && !do_dump && ((T==1 && !impl_->record_gdp_hist) || verify) &&
                   !(cur_pos_+1<128 && cur_pos_+T>=128) &&
                   !(cur_pos_<cfg_.dsa_topk && cur_pos_+T>cfg_.dsa_topk);
        int slot=(verify?3:0)+(cur_pos_+chunk>cfg_.dsa_topk?2:(cur_pos_+chunk>=128?1:0));
        auto& executable=impl_->steps[slot];
        if(!pipe)for(int t=0;t<chunk;t++){
            int tid=token_ids[done+t];
            if(tid<0||tid>=cfg_.vocab_size)tid=0;
            if(g0.table) reinterpret_cast<int*>(impl_->h_emb_stage)[t]=tid;
            else std::memcpy(impl_->h_emb_stage+size_t(t)*H,impl_->tok_embeddings.get()+size_t(tid)*H,H*2);
        }
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        if(graph)*impl_->host_pos=cur_pos_;
        if(!graph || !executable) {
        if(graph) {
            NC_CUDA_CHECK(cudaStreamBeginCapture(g0.stream,cudaStreamCaptureModeThreadLocal));
            impl_->capturing_step=true;
        }
        if(g0.table){
            NC_CUDA_CHECK(cudaMemcpy(g0.token_ids,prompt+(pipe?done:0),chunk*sizeof(int),cudaMemcpyHostToDevice));
            gather_emb<<<dim3((H+255)/256,chunk),256,0,g0.stream>>>(g0.table,g0.token_ids,g0.d_emb_in,H);
        }else{
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in,impl_->h_emb_stage,
                size_t(chunk)*H*2,cudaMemcpyHostToDevice,g0.stream));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if(graph || pipe){
                    NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                    NC_CUDA_CHECK(cudaEventRecord(gprev.handoff,gprev.stream));
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream,gprev.handoff,0));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams,gprev.d_streams,sbytes,cudaMemcpyDeviceToDevice,g.stream));
                    if(pipe){
                        // Source may reuse its activation buffer as soon as the peer read completes.
                        NC_CUDA_CHECK(cudaEventRecord(g.consumed,g.stream));
                        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                        NC_CUDA_CHECK(cudaStreamWaitEvent(gprev.stream,g.consumed,0));
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    }
                } else if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            if(graph) NC_CUDA_CHECK(cudaMemcpyAsync(g.live_pos,impl_->host_pos,sizeof(int),cudaMemcpyHostToDevice,g.stream));
            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            bool prev_fused_shortcut = false;
            bool prev_fused_attn = false;
            bool final_read_fused = false;
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                if (spec.ffn == FfnKind::MOE) {
                    if (opts_.hint_sink && bw.moe.device_map && chunk<=4) {
                        // Predict before this MoE runs. Reuse scratch only until the
                        // real shortcut projection overwrites it. No cross-device reads.
                        for (int j=b+1; j<b1; ++j) {
                            auto& future = impl_->blocks[j];
                            if (future.spec.ffn != FfnKind::MOE || !future.moe.device_map ||
                                future.spec.moe_idx != spec.moe_idx + opts_.hint_ahead) continue;
                            auto& m = future.moe;
                            moe_plan.target = future.spec.moe_idx;
                            nc_wide_read_rmsnorm(g.d_streams, m.d_shortcut_read_logit,
                                m.shortcut_pre_norm, g.d_shortcut, chunk, H, R, cfg_.norm_eps, g.stream);
                            nc_linear_f32(g.cublas, g.d_shortcut, m.gate, g.d_router_logits, chunk, g.d_fp8_deq, g.stream);
                            nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_task_tok, g.d_task_wt,
                                chunk, cfg_.num_experts, 10, 1.f, cfg_.router_bias_in_score_space, g.stream);
                            break;
                        }
                    }
                    if (!prev_fused_shortcut) {
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream);
                    }
                    prev_fused_shortcut = false;
                    impl_->begin_moe_routed(g, bw.moe, cfg_, g.d_shortcut, chunk,
                                            opts_.shortcut_overlap, opts_.promote_thresh,
                                            stats_, moe_plan);
                    if (moe_plan.target >= 0) {
                        for (int r=0; r<chunk; ++r) {
                            NcExpertHint hint{moe_plan.target, opts_.hint_ahead, r};
                            std::copy_n(g.route_host->predicted + 10*r, 10, hint.ids);
                            std::copy_n(g.route_host->score + 10*r, 10, hint.confidence);
                            opts_.hint_sink(opts_.hint_context, hint);
                        }
                    }
                }

                // GDP has no position-dependent host arguments. Capture only this
                // GPU island, outside routing, peer handoffs and the CPU join.
                bool segment=opts_.split_segments && chunk<=4 && !do_dump && spec.mixer==MixerKind::GDP;
                int key=8*b+2*(chunk-1)+int(impl_->record_gdp_hist);
                auto* exec=segment ? &g.segments[key] : nullptr;
                const bool fuse_attn_ffn = opts_.fuse_ops && !exec && bw.cvec_rank == 0 &&
                                           (spec.ffn == FfnKind::DENSE || spec.ffn == FfnKind::MOE);
                if(!exec || !*exec){
                if(exec)NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream,cudaStreamCaptureModeThreadLocal));
                if (!prev_fused_attn) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream);
                }
                prev_fused_attn = false;
                if (spec.mixer == MixerKind::GDP) {
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk);
                } else {
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk);
                }

                if (fuse_attn_ffn) {
                    nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                               bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                               cfg_.wide_max_forget,
                                               bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                               chunk, H, R, cfg_.norm_eps, g.stream);
                } else {
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                }
                if(exec){
                    cudaGraph_t dag=nullptr;
                    NC_CUDA_CHECK(cudaStreamEndCapture(g.stream,&dag));
                    auto rc=cudaGraphInstantiate(exec,dag,nullptr,nullptr,0);
                    cudaGraphDestroy(dag);
                    NC_CUDA_CHECK(rc);
                }
                }
                if(exec)NC_CUDA_CHECK(cudaGraphLaunch(*exec,g.stream));

                auto emit_ffn_write = [&](const __nv_bfloat16* u1, const __nv_bfloat16* u2) {
                    if (opts_.fuse_ops && !do_dump && bw.cvec_rank == 0 && !opts_.hint_sink) {
                        if (b + 1 < b1) {
                            const auto& nbw = impl_->blocks[(size_t)(b + 1)];
                            if (nbw.spec.ffn == FfnKind::MOE) {
                                nc_wide_write_read_rmsnorm(g.d_streams, u1, u2,
                                                           bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                                           cfg_.wide_max_forget,
                                                           nbw.moe.d_shortcut_read_logit, nbw.moe.shortcut_pre_norm,
                                                           g.d_shortcut, chunk, H, R, cfg_.norm_eps, g.stream);
                                prev_fused_shortcut = true;
                                return;
                            } else if (!opts_.split_segments) {
                                nc_wide_write_read_rmsnorm(g.d_streams, u1, u2,
                                                           bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                                           cfg_.wide_max_forget,
                                                           nbw.attn_conn.d_read_logit, nbw.attn_norm,
                                                           g.d_normed, chunk, H, R, cfg_.norm_eps, g.stream);
                                prev_fused_attn = true;
                                return;
                            }
                        } else if (gi == n_gpus - 1) {
                            nc_wide_write_read_rmsnorm(g.d_streams, u1, u2,
                                                       bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                                       cfg_.wide_max_forget,
                                                       g.d_readout_logit, g.d_final_norm_w,
                                                       g.d_final_h, chunk, H, R, cfg_.norm_eps, g.stream);
                            final_read_fused = true;
                            return;
                        }
                    }
                    nc_wide_write(g.d_streams, u1, u2,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                };

                if (spec.ffn == FfnKind::DENSE) {
                    if (!fuse_attn_ffn) {
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream);
                    }
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream);
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream);
                    emit_ffn_write(g.d_ffn_out, nullptr);
                } else if (spec.ffn == FfnKind::MOE) {
                    if (!fuse_attn_ffn) {
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream);
                    }
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_ffn_in,
                                             g.d_shared_out, g.d_routed_out,
                                             chunk, opts_.shortcut_overlap, stats_, moe_plan);
                    emit_ffn_write(g.d_routed_out, g.d_shared_out);
                }

                if (do_dump && done == 0 && (b < cfg_.num_blocks())) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
            if (gi == n_gpus - 1 && !final_read_fused) {
                NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                                     gl.d_final_norm_w, gl.d_final_h,
                                     chunk, H, R, cfg_.norm_eps, gl.stream);
            }
        }

        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

        // If MTP is loaded, populate MTP KV cache in ONE batched pass including the boundary pair
        // (token[done], prev_chunk_last_h) whenever done > 0 OR resuming from a prefix checkpoint (cur_pos_ > 0).
        if (impl_->mtp.loaded && !impl_->record_gdp_hist &&
            (T > 1 || (cur_pos_ > 0 && impl_->mtp.pos == cur_pos_ - 1))) {
            const bool need_boundary = (done > 0) || (cur_pos_ > 0 && impl_->mtp.pos == cur_pos_ - 1);
            if (need_boundary && impl_->mtp.pos < opts_.max_ctx) {
                impl_->pipe_ids=pipe?prompt+done:nullptr;
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
            if (mtp_batch > 0) {
                // Without a device embedding table, trunk and draft share a
                // pinned host buffer. A fully resident MoE has no router D2H
                // fence. Finish reading the buffer before either side rewrites it.
                bool shared_stage=impl_->split_fast && !gl.table && mtp_batch>1 &&
                                  !impl_->mtp.moe.device_map;
                if(shared_stage && placement_.total_moe_experts==placement_.total_vram_experts){
                    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
                    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                }
                impl_->pipe_ids=pipe?prompt+done+1:nullptr;
                impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                     mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                if(shared_stage && !is_last_chunk)NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }

        impl_->pipe_ids=nullptr;
        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        if(graph){
            nc_linear_f32(gl.cublas,gl.d_final_h,gl.output_w,gl.d_logits,chunk,gl.d_fp8_deq,gl.stream);
            for(int i=0;i<chunk;i++)
                nc_argmax_f32(gl.d_logits+size_t(i)*cfg_.vocab_size,cfg_.vocab_size,gl.d_argmax_id+i,gl.d_argmax_val+i,gl.stream);
            if(n_gpus>1) {
                NC_CUDA_CHECK(cudaEventRecord(gl.handoff,gl.stream));
                NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                NC_CUDA_CHECK(cudaStreamWaitEvent(g0.stream,gl.handoff,0));
            }
            cudaGraph_t dag=nullptr;
            impl_->capturing_step=false;
            NC_CUDA_CHECK(cudaStreamEndCapture(g0.stream,&dag));
            auto rc=cudaGraphInstantiate(&executable,dag,nullptr,nullptr,0);
            cudaGraphDestroy(dag);
            NC_CUDA_CHECK(rc);
        }
        } else {
            uint64_t hits=uint64_t(chunk)*cfg_.num_moe_layers*cfg_.num_experts_per_tok;
            stats_.total_expert_lookups+=hits;
            stats_.vram_expert_hits+=hits;
        }
        if(graph){
            NC_CUDA_CHECK(cudaGraphLaunch(executable,g0.stream));
            ++impl_->replays[slot];
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        }
        impl_->verify_ready=graph && verify;
        cur_pos_+=chunk;
        const auto* final_row=gl.d_final_h+size_t(chunk-1)*H;
        done += chunk;

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (!graph && (need_full_logits || out_greedy_id != nullptr)) {
                nc_linear_f32(gl.cublas, final_row, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                if(!graph) nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
    if (!impl_->record_gdp_hist) {
        live_tokens_.insert(live_tokens_.end(), token_ids, token_ids + T);
        if (impl_->mtp.loaded) live_mtp_pos_ = impl_->mtp.pos;
        if (opts_.suffix_draft) impl_->suffix.append(token_ids, T);
    }
    return true;
}

bool NcEngine::set_mtp_floor(float floor) {
    if(!impl_->split_fast || !impl_->mtp.loaded || opts_.graphs || !(floor>=0 && floor<=1))return false;
    opts_.mtp_floor=floor;
    return true;
}

// nc_next_u01() and sample_speculative_row() are defined in nc_speculative.hpp

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    if(tp_ && placement_.mtp_loaded && depth>0 && cur_pos_<opts_.max_ctx-1)
        return tp_->forward(*this,&last_token,1,std::min({depth,5,opts_.max_chunk-1,opts_.max_ctx-cur_pos_-1}),&out_tokens,nullptr,nullptr,err);
    return step_split(last_token,depth,out_tokens,err,nullptr,nullptr);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, NcSampleOpts& sample, std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    if (sample.temp <= 0.0f) return step_mtp_greedy(last_token, depth, out_tokens, err);
    return step_split(last_token, depth, out_tokens, err, nullptr, &sample);
}

bool NcEngine::step_split(int last_token,int depth,std::vector<int>& out_tokens,
                          std::string& err,std::vector<float>* first_logits, NcSampleOpts* sample) {
    if (!impl_->mtp.loaded || depth <= 0 || (impl_->split_fast && cur_pos_>=opts_.max_ctx-1)) {
        if (sample && sample->temp > 0.0f) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            bool acc_unused = false;
            out_tokens.push_back(sample_speculative_row(lg.data(), cfg_.vocab_size, *sample, -1, acc_unused));
            return true;
        }
        int nxt = 0;
        if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) return false;
        out_tokens.push_back(nxt);
        return true;
    }
    depth = impl_->split_fast ? std::min({depth,3,opts_.max_ctx-cur_pos_-1}) : std::min(depth,3); // history holds 1 + 3 = 4 positions
    if (opts_.specter_depth && !first_logits && depth > 1) {
        depth = impl_->specter.choose_depth(depth, false);
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    int saved_mtp_pos = m.pos;
    if(!impl_->phase(1,stats_,err))return false;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    using Clock=std::chrono::steady_clock;
    const bool need_timing = opts_.split_profile || opts_.specter_depth;
    auto start=need_timing ? Clock::now() : Clock::time_point{};

    // 1. Draft `depth` tokens: try SuffixDecoding (VRAM-0 CPU) first, else 1-layer MTP head (+ optional FR-Spec shortlist)
    impl_->prefill=false;
    if(impl_->cache_budget)impl_->admissions.begin(impl_->cache_budget);
    std::vector<int> draft_ids;
    draft_ids.reserve((size_t)depth);
    bool used_suffix = false;
    bool did_flush = false;
    if (opts_.suffix_draft && !first_logits) {
        int mlen = impl_->suffix.draft_after(last_token, depth, opts_.suffix_min_match, draft_ids);
        if (mlen > 0 && !draft_ids.empty()) {
            used_suffix = true;
            if ((int)impl_->mtp_pending_toks.size() + 1 + (int)draft_ids.size() > GpuCtx::MTP_PENDING_MAX) {
                impl_->flush_mtp_pending(gl, cfg_, opts_.max_ctx, opts_.max_chunk,
                                         impl_->split_fast && opts_.shortcut_overlap, stats_);
                did_flush = true;
            }
            // Save pre-verify prev_h for verify_in[0] (= last_token) before forward_tokens overwrites d_saved_last_h
            cudaMemcpyAsync(gl.d_mtp_pending_h + impl_->mtp_pending_toks.size() * (size_t)H,
                            gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }
    }

    if (!used_suffix) {
        if (!impl_->mtp_pending_toks.empty()) {
            impl_->flush_mtp_pending(gl, cfg_, opts_.max_ctx, opts_.max_chunk,
                                     impl_->split_fast && opts_.shortcut_overlap, stats_);
            saved_mtp_pos = m.pos;
            did_flush = true;
        }
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;
        const bool use_draft_head = (gl.draft_output_w.N > 0 && gl.draft_output_w.N < cfg_.vocab_size);
        const int draft_V = use_draft_head ? gl.draft_output_w.N : cfg_.vocab_size;

        for (int d = 0; d < depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, use_draft_head ? gl.draft_output_w : gl.output_w,
                          gl.d_logits, 1, gl.d_fp8_deq, gl.stream);
            nc_argmax_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            const float eff_floor = (opts_.specter_depth && !first_logits)
                ? impl_->specter.dynamic_floor(d, opts_.mtp_floor)
                : opts_.mtp_floor;
            int pair[2]={};
            if(eff_floor>0){
                draft_sum<<<32,256,0,gl.stream>>>(gl.d_logits,draft_V,gl.d_argmax_val);
                draft_probability<<<1,32,0,gl.stream>>>(gl.d_argmax_val,gl.d_argmax_id);
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(pair,gl.d_argmax_id,eff_floor>0?sizeof(pair):sizeof(int),
                                          cudaMemcpyDeviceToHost,gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            int pred = use_draft_head ? gl.h_draft_to_vocab[(size_t)pair[0]] : pair[0];
            float probability;
            std::memcpy(&probability,pair+1,sizeof(float));
            if(!draft_allowed(probability,eff_floor))break;
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();
    auto draft_end=need_timing ? Clock::now() : Clock::time_point{};
    auto misses=stats_.cpu_expert_misses, groups=stats_.cpu_groups;
    auto lookups_before=stats_.total_expert_lookups, hits_before=stats_.vram_expert_hits;
    double hot=stats_.hot_ms;
    ++stats_.widths[Vlen-1];

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;
    float cur_hit_rate = impl_->ema_hit_rate;
    if (opts_.specter_depth) {
        uint64_t dl = stats_.total_expert_lookups - lookups_before;
        uint64_t dh = stats_.vram_expert_hits - hits_before;
        if (dl > 0) cur_hit_rate = (float)((double)dh / (double)dl);
    }

    // 3. Exact greedy or speculative sampling verification over all Vlen<=4 verify positions!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const bool do_sample = (sample != nullptr && sample->temp > 0.0f && !first_logits);
    if(!impl_->verify_ready){
        nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream);
        if (!do_sample) {
            for (int i = 0; i < Vlen; ++i) {
                nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                              gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
            }
        }
    }
    int accepted = 0;
    if (do_sample) {
        static thread_local std::vector<float> row_logits;
        row_logits.resize((size_t)cfg_.vocab_size);
        bool all_acc = true;
        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            NC_CUDA_CHECK(cudaMemcpyAsync(row_logits.data(),
                                          gl.d_logits + (size_t)d * cfg_.vocab_size,
                                          (size_t)cfg_.vocab_size * sizeof(float),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            bool ok_acc = false;
            int tok = sample_speculative_row(row_logits.data(), cfg_.vocab_size, *sample, draft_ids[(size_t)d], ok_acc);
            if (impl_->split_fast && tok == 2) {
                out_tokens.push_back(2);
                all_acc = false;
                break;
            }
            out_tokens.push_back(tok);
            if (ok_acc) {
                accepted++;
            } else {
                all_acc = false;
                break;
            }
        }
        if (all_acc) {
            NC_CUDA_CHECK(cudaMemcpyAsync(row_logits.data(),
                                          gl.d_logits + (size_t)draft_ids.size() * cfg_.vocab_size,
                                          (size_t)cfg_.vocab_size * sizeof(float),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            bool bonus_unused = false;
            int bonus = sample_speculative_row(row_logits.data(), cfg_.vocab_size, *sample, -1, bonus_unused);
            out_tokens.push_back(bonus);
        }
        if(opts_.split_profile){
            stats_.draft_ms+=std::chrono::duration<double,std::milli>(draft_end-start).count();
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-draft_end).count();
            stats_.verify_ms+=ms;
            if(Vlen==4){
                ++stats_.four_windows;
                stats_.four_misses+=stats_.cpu_expert_misses-misses;
                stats_.four_groups+=stats_.cpu_groups-groups;
                stats_.four_hot_ms+=stats_.hot_ms-hot;
                stats_.four_verify_ms+=ms;
            }
        }
    } else {
        if(first_logits){
            first_logits->resize(cfg_.vocab_size);
            NC_CUDA_CHECK(cudaMemcpyAsync(first_logits->data(),gl.d_logits,
                size_t(cfg_.vocab_size)*sizeof(float),cudaMemcpyDeviceToHost,gl.stream));
        }
        std::vector<int> target_ids((size_t)Vlen);
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if(opts_.split_profile){
            stats_.draft_ms+=std::chrono::duration<double,std::milli>(draft_end-start).count();
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-draft_end).count();
            stats_.verify_ms+=ms;
            if(Vlen==4){
                ++stats_.four_windows;
                stats_.four_misses+=stats_.cpu_expert_misses-misses;
                stats_.four_groups+=stats_.cpu_groups-groups;
                stats_.four_hot_ms+=stats_.hot_ms-hot;
                stats_.four_verify_ms+=ms;
            }
        }

        // The teacher supplies the next token. Commit one target row even on agreement.
        if(first_logits)out_tokens.push_back(target_ids.front());
        else for (int d = 0; d < (int)draft_ids.size(); ++d) {
            // Match TP4: emit EOS but leave it unconsumed. Otherwise the next
            // chat turn starts at a different batch boundary than ordinary Base.
            if (impl_->split_fast && target_ids[d]==2) {
                out_tokens.push_back(2);
                break;
            }
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (!first_logits && accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    }

    stats_.mtp_drafted += (uint64_t)draft_ids.size();
    stats_.mtp_accepted += (uint64_t)accepted;
    stats_.mtp_steps += 1;
    if (opts_.specter_depth && !first_logits) {
        double step_draft_ms = std::chrono::duration<double, std::milli>(draft_end - start).count();
        double step_verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - draft_end).count();
        impl_->specter.update(Vlen, (int)draft_ids.size(), accepted, step_draft_ms, step_verify_ms,
                              used_suffix, did_flush, cur_hit_rate, impl_->ema_hit_rate);
        impl_->ema_hit_rate = 0.85f * impl_->ema_hit_rate + 0.15f * cur_hit_rate;
    }
    if (used_suffix) {
        stats_.suffix_steps += 1;
        stats_.suffix_drafted += (uint64_t)draft_ids.size();
        stats_.suffix_accepted += (uint64_t)accepted;
    }
    if (opts_.suffix_draft && !first_logits) {
        impl_->suffix.append(verify_in.data(), accepted + 1);
    }

    // 4. Commit or rollback on-device GDP state to exact index `accepted`
#if defined(__HIP_PLATFORM_AMD__)
    // Phase 6B-2: Zero-History commit advances all read-only verified GDP layers by (accepted + 1) tokens in 1 launch!
    for (size_t gi = 0; gi < impl_->gpus.size(); ++gi) {
        auto& g = impl_->gpus[gi];
        if (g.d_gdp_commit_descs != nullptr && g.n_gdp_commit_descs > 0) {
            cudaSetDevice(g.dev_id);
            hip_gdp_prefill::launch_gdp_commit(
                g.d_gdp_commit_descs, g.n_gdp_commit_descs, accepted + 1,
                cfg_.gdp_n_v_heads, cfg_.gdp_decay_lower_bound, g.stream);
        }
    }
#endif
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            cudaSetDevice(g.dev_id);
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            if (!gs.ssm_hist) continue;
            cudaMemcpyAsync(gs.q_conv, gs.q_conv_hist + (size_t)accepted * q_sz, q_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv, gs.k_conv_hist + (size_t)accepted * k_sz, k_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv, gs.v_conv_hist + (size_t)accepted * v_sz, v_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm,    gs.ssm_hist    + (size_t)accepted * s_sz, s_sz * 4, cudaMemcpyDeviceToDevice, g.stream);
        }
        if (opts_.graphs) {
            auto& root=impl_->gpus.front();
            for (size_t r=1;r<impl_->gpus.size();++r) {
                auto& g=impl_->gpus[r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaEventRecord(g.handoff,g.stream));
                NC_CUDA_CHECK(cudaSetDevice(root.dev_id));
                NC_CUDA_CHECK(cudaStreamWaitEvent(root.stream,g.handoff,0));
            }
        }
        cur_pos_ = saved_pos + accepted + 1;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        if (!used_suffix) {
            m.pos = saved_mtp_pos + accepted + 1;
        }
    } else if (!used_suffix) {
        // All drafts accepted + bonus token! Fill the 1 missing MTP KV slot for draft_{depth-1} so MTP cache stays 100% contiguous!
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        // At K=0 the rejected draft already appended the one committed
        // input to the draft KV. Do not roll it back or run it twice.
        m.pos = saved_mtp_pos + std::max(accepted,1);
        if (m.pos < opts_.max_ctx && accepted > 0) {
            impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                gl.d_mtp_x, impl_->split_fast && opts_.shortcut_overlap, 0, stats_);
        }
        // d_saved_last_h already points to gl.d_final_h[accepted] (last row of verify_in)!
    }
    if (used_suffix) {
        // Queue committed verify_in[0..accepted] for lazy batched MTP KV catchup.
        // Slot `p0` already received pre-verify d_saved_last_h for verify_in[0].
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const size_t p0 = impl_->mtp_pending_toks.size();
        if (accepted > 0) {
            cudaMemcpyAsync(gl.d_mtp_pending_h + (p0 + 1) * (size_t)H,
                            gl.d_final_h, (size_t)accepted * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }
        for (int j = 0; j <= accepted; ++j) {
            impl_->mtp_pending_toks.push_back(verify_in[(size_t)j]);
        }
    }
    for (int j = 0; j <= accepted; ++j) {
        live_tokens_.push_back(verify_in[(size_t)j]);
    }
    if (impl_->mtp.loaded) live_mtp_pos_ = impl_->mtp.pos;
    return true;
}

// ============================================================================
// Phase 5 Unit Test Entry Points (HIP Wave32 WMMA MoE & Fused GDP Parity)
// ============================================================================
bool nc_test_hip_mxfp4_wmma_parity(double& out_cos, double& out_max_abs) {
    out_cos = 0.0; out_max_abs = 999.0;
#if !defined(__HIP_PLATFORM_AMD__)
    out_cos = 1.0; out_max_abs = 0.0;
    return true;
#else
    if (!hip_wmma::wmma_enabled()) { out_cos = 1.0; out_max_abs = 0.0; return true; }
    // Test 3 experts hitting all 3 WMMA buckets: e0=10 pairs (NT_M=1), e1=24 pairs (NT_M=2), e2=72 pairs (NT_M=4 + NT_M=1)
    const int L = 768, I = 4096, E = 3;
    const int T = 72;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);
    const size_t estr = w1p + w1s + w2p + w2s;

    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 20261221u;
    std::vector<uint8_t> h_pool((size_t)E * estr);
    for (int e = 0; e < E; ++e) {
        uint8_t* base = h_pool.data() + (size_t)e * estr;
        for (size_t i = 0; i < w1p; ++i) base[i] = (uint8_t)(rng_u32(st) & 0xFF);
        for (size_t i = 0; i < w1s; ++i) base[w1p + i] = (uint8_t)(124 + (rng_u32(st) % 5));
        for (size_t i = 0; i < w2p; ++i) base[w1p + w1s + i] = (uint8_t)(rng_u32(st) & 0xFF);
        for (size_t i = 0; i < w2s; ++i) base[w1p + w1s + w2p + i] = (uint8_t)(123 + (rng_u32(st) % 5));
    }
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.35f;
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        h_x_bf16[i] = (uint16_t)(u >> 16);
        std::memcpy(&h_x_f32[i], &u, 4);
    }

    std::vector<std::vector<hip_wmma::PairRef>> exp_pairs(3);
    for (int t = 0; t < 10; ++t) exp_pairs[0].push_back({t, 0, 0.7f});
    for (int t = 0; t < 24; ++t) exp_pairs[1].push_back({t, 1, 0.5f});
    for (int t = 0; t < 72; ++t) exp_pairs[2].push_back({t, 2, 0.9f});

    hip_wmma::BatchWorklist wl;
    std::vector<int> stamp, to_aidx;
    std::vector<std::vector<std::pair<int, int>>> tkp;
    int sgen = 0;
    hip_wmma::build_batch_worklist({{0, 0}, {1, 1}, {2, 2}}, exp_pairs, T, wl, stamp, to_aidx, tkp, sgen);

    // CPU reference using CpuMxfp4Pool
    std::vector<float> ref((size_t)T * L, 0.0f);
    {
        CpuMxfp4Pool cpu(4, true, false);
        std::vector<CpuExpertGroup> grps;
        for (int e = 0; e < E; ++e) {
            const uint8_t* bp = h_pool.data() + (size_t)e * estr;
            for (size_t i = 0; i < exp_pairs[(size_t)e].size(); i += 8) {
                CpuExpertGroup cg{};
                cg.fmt = ExpertFmt::MXFP4;
                cg.w1_packed = bp; cg.w1_scale = bp + w1p;
                cg.w2_packed = bp + w1p + w1s; cg.w2_scale = bp + w1p + w1s + w2p;
                cg.count = (int)std::min<size_t>(8, exp_pairs[(size_t)e].size() - i);
                for (int j = 0; j < cg.count; ++j) {
                    cg.token_idx[j] = exp_pairs[(size_t)e][i + j].tok;
                    cg.weight[j] = exp_pairs[(size_t)e][i + j].wt;
                }
                grps.push_back(cg);
            }
        }
        cpu.run_groups(grps.data(), (int)grps.size(), h_x_f32.data(), ref.data(), T, L, I, 16.0f);
    }

    uint8_t* d_pool = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_inter = nullptr;
    float* d_partial = nullptr;
    float* d_accum = nullptr;
    int8_t* d_aq = nullptr;
    float* d_asc = nullptr;
    int* d_meta = nullptr;
    const size_t meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(wl.np, T);
    cudaMalloc(&d_pool, h_pool.size());
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)wl.np * I * 2);
    cudaMalloc(&d_partial, (size_t)wl.np * L * 4);
    cudaMalloc(&d_accum, (size_t)T * L * 4);
    cudaMalloc(&d_aq, (size_t)wl.np * I);
    cudaMalloc(&d_asc, (size_t)wl.np * (I / 128) * 4);
    cudaMalloc(&d_meta, meta_ints * 4);

    cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_accum, 0, (size_t)T * L * 4);

    sm86::mx::Pool pool{d_pool, estr, w1p, w1p + w1s, w1p + w1s + w2p};
    hip_wmma::DeviceWorkBuf db{};
    db.d_inter = d_inter; db.d_partial = d_partial;
    db.d_aq_i8 = d_aq; db.d_asc_f32 = d_asc;
    db.d_meta = d_meta; db.d_meta_ints = meta_ints; db.max_pairs = wl.np;

    bool ok = hip_wmma::launch_mxfp4_batch_wmma(pool, d_x, d_accum, wl, db, I, 16.0f, 0);
    cudaDeviceSynchronize();
    ok &= (cudaGetLastError() == cudaSuccess);

    std::vector<float> got((size_t)T * L, 0.0f);
    cudaMemcpy(got.data(), d_accum, got.size() * 4, cudaMemcpyDeviceToHost);

    cudaFree(d_pool); cudaFree(d_x); cudaFree(d_inter); cudaFree(d_partial);
    cudaFree(d_accum); cudaFree(d_aq); cudaFree(d_asc); cudaFree(d_meta);

    double dot = 0, na = 0, nb = 0, mabs = 0, max_ref = 1e-6;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ok = false; break; }
        dot += (double)ref[i] * got[i];
        na += (double)ref[i] * ref[i];
        nb += (double)got[i] * got[i];
        mabs = std::max(mabs, std::abs((double)ref[i] - got[i]));
        max_ref = std::max(max_ref, std::abs((double)ref[i]));
    }
    out_cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
    out_max_abs = mabs / max_ref;
    return ok && out_cos >= 0.9995 && out_max_abs <= 0.02;
#endif
}

bool nc_test_hip_qtip3_wmma_parity(double& out_cos, double& out_max_abs) {
    out_cos = 0.0; out_max_abs = 999.0;
#if !defined(__HIP_PLATFORM_AMD__)
    out_cos = 1.0; out_max_abs = 0.0;
    return true;
#else
    if (!hip_wmma::wmma_enabled()) { out_cos = 1.0; out_max_abs = 0.0; return true; }
    const int L = 768, I = 4096, E = 2, T = 80;
    const QtipExpertLayout lay = QtipExpertLayout::make(I, L);
    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 99887766u;

    std::vector<float> h_lut(256);
    std::vector<uint16_t> h_lut_bf16(256);
    for (int i = 0; i < 256; ++i) {
        float v = ((float)i / 127.5f - 1.0f) * 1.5f;
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        h_lut_bf16[i] = (uint16_t)(u >> 16);
        std::memcpy(&h_lut[i], &u, 4);
    }
    std::vector<float> h_su1(L), h_su2(I);
    for (int i = 0; i < L; ++i) h_su1[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < I; ++i) h_su2[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;

    std::vector<uint8_t> h_pool((size_t)E * lay.total());
    for (int e = 0; e < E; ++e) {
        uint8_t* bp = h_pool.data() + (size_t)e * lay.total();
        for (size_t i = 0; i < lay.off_w1_sv(); ++i) bp[i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv1 = reinterpret_cast<uint16_t*>(bp + lay.off_w1_sv());
        for (int r = 0; r < I; ++r) sv1[r] = 0x2C00; // fp16 0.0625
        const size_t w2_tbytes = lay.off_w2_sv() - lay.off_w2_trellis();
        for (size_t i = 0; i < w2_tbytes; ++i) bp[lay.off_w2_trellis() + i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv2 = reinterpret_cast<uint16_t*>(bp + lay.off_w2_sv());
        for (int r = 0; r < L; ++r) sv2[r] = 0x2C00; // fp16 0.0625
    }

    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.4f;
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        h_x_bf16[i] = (uint16_t)(u >> 16);
        std::memcpy(&h_x_f32[i], &u, 4);
    }

    // e0: 12 pairs (NT_M=1), e1: 80 pairs (NT_M=8)
    std::vector<std::vector<hip_wmma::PairRef>> exp_pairs(2);
    for (int t = 0; t < 12; ++t) exp_pairs[0].push_back({t, 0, 0.8f});
    for (int t = 0; t < 80; ++t) exp_pairs[1].push_back({t, 1, 0.6f});

    hip_wmma::BatchWorklist wl;
    std::vector<int> stamp, to_aidx;
    std::vector<std::vector<std::pair<int, int>>> tkp;
    int sgen = 0;
    hip_wmma::build_batch_worklist({{0, 0}, {1, 1}}, exp_pairs, T, wl, stamp, to_aidx, tkp, sgen, true);

    // CPU reference via CpuMxfp4Pool (QTIP3 AVX2/scalar)
    std::vector<float> ref((size_t)T * L, 0.0f);
    {
        CpuMxfp4Pool cpu(4, true, false);
        std::vector<CpuExpertGroup> grps;
        for (int e = 0; e < E; ++e) {
            const uint8_t* bp = h_pool.data() + (size_t)e * lay.total();
            for (size_t i = 0; i < exp_pairs[(size_t)e].size(); i += 8) {
                CpuExpertGroup cg{};
                cg.fmt = ExpertFmt::QTIP3;
                cg.w1_packed = bp; cg.w1_scale = bp + lay.off_w1_sv();
                cg.w2_packed = bp + lay.off_w2_trellis(); cg.w2_scale = bp + lay.off_w2_sv();
                cg.qtip_su_w1 = h_su1.data(); cg.qtip_su_w2 = h_su2.data();
                cg.qtip_lut = h_lut.data(); cg.qtip_L_bits = 14; cg.qtip_cb = 3;
                cg.count = (int)std::min<size_t>(8, exp_pairs[(size_t)e].size() - i);
                for (int j = 0; j < cg.count; ++j) {
                    cg.token_idx[j] = exp_pairs[(size_t)e][i + j].tok;
                    cg.weight[j] = exp_pairs[(size_t)e][i + j].wt;
                }
                grps.push_back(cg);
            }
        }
        cpu.run_groups(grps.data(), (int)grps.size(), h_x_f32.data(), ref.data(), T, L, I, 16.0f);
    }

    uint8_t* d_pool = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_xrot = nullptr, *d_inter = nullptr;
    float *d_su1 = nullptr, *d_su2 = nullptr, *d_partial = nullptr, *d_accum = nullptr;
    uint16_t* d_lut = nullptr;
    int* d_meta = nullptr;
    const size_t meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(wl.np, T);
    cudaMalloc(&d_pool, h_pool.size());
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_xrot, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)wl.np * I * 2);
    cudaMalloc(&d_partial, (size_t)wl.np * L * 4);
    cudaMalloc(&d_accum, (size_t)T * L * 4);
    cudaMalloc(&d_su1, L * 4);
    cudaMalloc(&d_su2, I * 4);
    cudaMalloc(&d_lut, 256 * 2);
    cudaMalloc(&d_meta, meta_ints * 4);

    cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_su1, h_su1.data(), L * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_su2, h_su2.data(), I * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lut, h_lut_bf16.data(), 256 * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_accum, 0, (size_t)T * L * 4);

    sm86::qtip::k_had128_su_bf16<<<T * (L / 128), 32, 0, 0>>>(d_x, d_su1, d_xrot, L);
    sm86::qtip::QtipPool qpool{d_pool, lay.total(), lay.off_w1_sv(), lay.off_w2_trellis(), lay.off_w2_sv(),
                               nullptr, d_su1, d_su2, d_lut, 14, 3};
    hip_wmma::DeviceWorkBuf db{};
    db.d_inter = d_inter; db.d_partial = d_partial;
    db.d_meta = d_meta; db.d_meta_ints = meta_ints; db.max_pairs = wl.np;

    bool ok = hip_wmma::launch_qtip3_batch_wmma(qpool, d_xrot, d_accum, wl, db, I, 16.0f, 0);
    cudaDeviceSynchronize();
    ok &= (cudaGetLastError() == cudaSuccess);

    std::vector<float> got((size_t)T * L, 0.0f);
    cudaMemcpy(got.data(), d_accum, got.size() * 4, cudaMemcpyDeviceToHost);

    cudaFree(d_pool); cudaFree(d_x); cudaFree(d_xrot); cudaFree(d_inter);
    cudaFree(d_partial); cudaFree(d_accum); cudaFree(d_su1); cudaFree(d_su2);
    cudaFree(d_lut); cudaFree(d_meta);

    double dot = 0, na = 0, nb = 0, mabs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ok = false; break; }
        dot += (double)ref[i] * got[i];
        na += (double)ref[i] * ref[i];
        nb += (double)got[i] * got[i];
        mabs = std::max(mabs, std::abs((double)ref[i] - got[i]));
    }
    out_cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
    out_max_abs = mabs;
    return ok && out_cos >= 0.9995 && out_max_abs <= 0.02;
#endif
}

// Mixed QTIP v2 GPU Wave32 (split_hot_qtip T=1 & T=4) + WMMA (launch_qtip3_batch_wmma) parity test:
// 10 distinct experts per token: e=0..2 K3 HYB_Q8, e=3..6 K2 HYB_Q4, e=7..9 K2/K3 (2.5bit) HYB_Q8!
bool nc_test_hip_qtip_v2_parity(double& out_cos_hot, double& out_cos_wmma, double& out_max_abs) {
    out_cos_hot = 0.0; out_cos_wmma = 0.0; out_max_abs = 999.0;
#if !defined(__HIP_PLATFORM_AMD__)
    out_cos_hot = 1.0; out_cos_wmma = 1.0; out_max_abs = 0.0;
    return true;
#else
    const int L = 768, I = 4096, E = 10, T = 4;
    QtipExpertLayout lays[E];
    uint8_t kw1s[E], kw2s[E], cbs[E];
    for (int e = 0; e < E; ++e) {
        if (e < 3)      { kw1s[e] = 3; kw2s[e] = 3; cbs[e] = 3; }
        else if (e < 7) { kw1s[e] = 2; kw2s[e] = 2; cbs[e] = 5; }
        else            { kw1s[e] = 2; kw2s[e] = 3; cbs[e] = 3; }
        lays[e] = QtipExpertLayout::make(I, L, kw1s[e], kw2s[e]);
    }

    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 13579246u;

    std::vector<float> h_lut(256), h_lut_q4(16);
    std::vector<uint16_t> h_lut_bf16(256), h_lut_q4_bf16(16);
    auto to_bf16_round = [](float v, uint16_t& bf, float& f_out) {
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        bf = (uint16_t)(u >> 16);
        std::memcpy(&f_out, &u, 4);
    };
    for (int i = 0; i < 256; ++i) to_bf16_round(((float)i / 127.5f - 1.0f) * 1.4f, h_lut_bf16[i], h_lut[i]);
    for (int i = 0; i < 16;  ++i) to_bf16_round(((float)i / 7.5f   - 1.0f) * 1.4f, h_lut_q4_bf16[i], h_lut_q4[i]);

    std::vector<float> h_su1(L), h_su2(I);
    for (int i = 0; i < L; ++i) h_su1[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < I; ++i) h_su2[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;

    QtipSlotDesc h_slots[E]{};
    size_t tot_pool = 0;
    for (int e = 0; e < E; ++e) {
        h_slots[e] = QtipSlotDesc{static_cast<uint32_t>(tot_pool >> 8), kw1s[e], kw2s[e], cbs[e], 0};
        tot_pool += lays[e].total();
    }
    std::vector<uint8_t> h_pool(tot_pool, 0);
    for (int e = 0; e < E; ++e) {
        uint8_t* bp = h_pool.data() + ((size_t)h_slots[e].off_256 << 8);
        for (size_t i = 0; i < lays[e].off_w1_sv(); ++i) bp[i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv1 = reinterpret_cast<uint16_t*>(bp + lays[e].off_w1_sv());
        for (int r = 0; r < I; ++r) sv1[r] = 0x2C00; // 0.0625
        for (size_t i = 0; i < lays[e].w2_trellis; ++i) bp[lays[e].off_w2_trellis() + i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv2 = reinterpret_cast<uint16_t*>(bp + lays[e].off_w2_sv());
        for (int r = 0; r < L; ++r) sv2[r] = 0x2C00; // 0.0625
    }

    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.4f;
        to_bf16_round(v, h_x_bf16[i], h_x_f32[i]);
    }

    // Distinct Top-10 experts per token (t=0..3) -> max 4 hits/expert (exact split_hot geometry!)
    int h_ids[40];
    float h_wts[40];
    std::vector<std::vector<hip_wmma::PairRef>> exp_pairs(E);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 10; ++k) {
            int e = (t * 3 + k) % E;
            float w = 0.08f + 0.01f * k;
            h_ids[t * 10 + k] = e;
            h_wts[t * 10 + k] = w;
            exp_pairs[(size_t)e].push_back({t, k, w});
        }
    }

    std::vector<float> ref((size_t)T * L, 0.0f);
    {
        CpuMxfp4Pool cpu(4, true, false);
        std::vector<CpuExpertGroup> grps;
        for (int e = 0; e < E; ++e) {
            const uint8_t* bp = h_pool.data() + ((size_t)h_slots[e].off_256 << 8);
            for (size_t i = 0; i < exp_pairs[(size_t)e].size(); i += 8) {
                CpuExpertGroup cg{};
                cg.fmt = ExpertFmt::QTIP3;
                cg.w1_packed = bp; cg.w1_scale = bp + lays[e].off_w1_sv();
                cg.w2_packed = bp + lays[e].off_w2_trellis(); cg.w2_scale = bp + lays[e].off_w2_sv();
                cg.qtip_su_w1 = h_su1.data(); cg.qtip_su_w2 = h_su2.data();
                cg.qtip_lut = (cbs[e] == 5) ? h_lut_q4.data() : h_lut.data();
                cg.qtip_L_bits = 14; cg.qtip_cb = cbs[e];
                cg.qtip_k_w1 = kw1s[e]; cg.qtip_k_w2 = kw2s[e];
                cg.count = (int)std::min<size_t>(8, exp_pairs[(size_t)e].size() - i);
                for (int j = 0; j < cg.count; ++j) {
                    cg.token_idx[j] = exp_pairs[(size_t)e][i + j].tok;
                    cg.weight[j]    = exp_pairs[(size_t)e][i + j].wt;
                }
                grps.push_back(cg);
            }
        }
        cpu.run_groups(grps.data(), (int)grps.size(), h_x_f32.data(), ref.data(), T, L, I, 16.0f);
    }

    uint8_t* d_pool = nullptr;
    QtipSlotDesc* d_slots = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_xrot = nullptr, *d_inter = nullptr;
    float *d_su1 = nullptr, *d_su2 = nullptr, *d_partial = nullptr, *d_acc_hot = nullptr, *d_acc_t1 = nullptr, *d_acc_wmma = nullptr, *d_wts = nullptr;
    int *d_ids = nullptr, *d_meta = nullptr;
    uint16_t *d_lut = nullptr, *d_lut_q4 = nullptr;
    sm86::mx::Tile* d_tiles = nullptr;

    std::vector<std::pair<int, int>> es_list;
    for (int e = 0; e < E; ++e) es_list.push_back({e, e});
    hip_wmma::BatchWorklist wl;
    std::vector<int> stamp, to_aidx;
    std::vector<std::vector<std::pair<int, int>>> tkp;
    int sgen = 0;
    hip_wmma::build_batch_worklist(es_list, exp_pairs, T, wl, stamp, to_aidx, tkp, sgen, false);
    const size_t meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(wl.np, T);

    cudaMalloc(&d_pool, h_pool.size());
    cudaMalloc(&d_slots, sizeof(h_slots));
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_xrot, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)40 * I * 2);
    cudaMalloc(&d_partial, (size_t)40 * L * 4);
    cudaMalloc(&d_acc_hot, (size_t)T * L * 4);
    cudaMalloc(&d_acc_t1, (size_t)L * 4);
    cudaMalloc(&d_acc_wmma, (size_t)T * L * 4);
    cudaMalloc(&d_su1, L * 4);
    cudaMalloc(&d_su2, I * 4);
    cudaMalloc(&d_lut, 256 * 2);
    cudaMalloc(&d_lut_q4, 16 * 2);
    cudaMalloc(&d_ids, sizeof(h_ids));
    cudaMalloc(&d_wts, sizeof(h_wts));
    cudaMalloc(&d_tiles, 64 * sizeof(sm86::mx::Tile));
    cudaMalloc(&d_meta, meta_ints * 4);

    cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_su1, h_su1.data(), L * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_su2, h_su2.data(), I * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lut, h_lut_bf16.data(), 256 * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lut_q4, h_lut_q4_bf16.data(), 16 * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts, sizeof(h_wts), cudaMemcpyHostToDevice);
    cudaMemset(d_acc_hot, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_t1, 0, (size_t)L * 4);
    cudaMemset(d_acc_wmma, 0, (size_t)T * L * 4);

    sm86::qtip::QtipPool qpool{d_pool, 0, 0, 0, 0, nullptr, d_su1, d_su2, d_lut, 14, 3, d_lut_q4, d_slots};
    sm86::qtip::QtipWork qwork{d_tiles, d_xrot, d_inter, d_partial};

    // 1a) Wave32 split_hot_qtip T=1 (k_qtip_v2_gemv_split1)
    sm86::qtip::split_hot_qtip(d_x, qpool, d_ids, d_wts, qwork, d_acc_t1, 1, I, 0, nullptr, 16.0f);
    // 1b) Wave32 split_hot_qtip T=4 (k_qtip_v2_vecpair)
    sm86::qtip::split_hot_qtip(d_x, qpool, d_ids, d_wts, qwork, d_acc_hot, T, I, 0, nullptr, 16.0f);

    // 2) WMMA launch_qtip3_batch_wmma
    sm86::qtip::k_had128_su_bf16<<<T * (L / 128), 32, 0, 0>>>(d_x, d_su1, d_xrot, L);
    hip_wmma::DeviceWorkBuf db{};
    db.d_inter = d_inter; db.d_partial = d_partial;
    db.d_meta = d_meta; db.d_meta_ints = meta_ints; db.max_pairs = wl.np;
    bool ok = hip_wmma::launch_qtip3_batch_wmma(qpool, d_xrot, d_acc_wmma, wl, db, I, 16.0f, 0);
    cudaDeviceSynchronize();
    ok &= (cudaGetLastError() == cudaSuccess);

    std::vector<float> got_hot((size_t)T * L, 0.0f), got_t1((size_t)L, 0.0f), got_wmma((size_t)T * L, 0.0f);
    cudaMemcpy(got_hot.data(), d_acc_hot, got_hot.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_t1.data(), d_acc_t1, got_t1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_wmma.data(), d_acc_wmma, got_wmma.size() * 4, cudaMemcpyDeviceToHost);

    cudaFree(d_pool); cudaFree(d_slots); cudaFree(d_x); cudaFree(d_xrot);
    cudaFree(d_inter); cudaFree(d_partial); cudaFree(d_acc_hot); cudaFree(d_acc_t1); cudaFree(d_acc_wmma);
    cudaFree(d_su1); cudaFree(d_su2); cudaFree(d_lut); cudaFree(d_lut_q4);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_tiles); cudaFree(d_meta);

    auto calc_err = [&](const float* got, size_t n, double& c_out, double& m_out) {
        double dot = 0, na = 0, nb = 0, mabs = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(got[i])) { ok = false; return; }
            dot += (double)ref[i] * got[i];
            na += (double)ref[i] * ref[i];
            nb += (double)got[i] * got[i];
            mabs = std::max(mabs, std::abs((double)ref[i] - got[i]));
        }
        c_out = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
        m_out = mabs;
    };
    double mh = 0, mt1 = 0, mw = 0, cos_t1 = 0;
    calc_err(got_hot.data(), ref.size(), out_cos_hot, mh);
    calc_err(got_t1.data(), (size_t)L, cos_t1, mt1);
    calc_err(got_wmma.data(), ref.size(), out_cos_wmma, mw);
    out_cos_hot = std::min(out_cos_hot, cos_t1);
    out_max_abs = std::max({mh, mt1, mw});
    return ok && out_cos_hot >= 0.9995 && out_cos_wmma >= 0.9995 && out_max_abs <= 0.02;
#endif
}

bool nc_test_hip_gdp_fused_parity(double& out_max_abs, bool& out_conv_exact) {
    out_max_abs = 999.0; out_conv_exact = false;
#if !defined(__HIP_PLATFORM_AMD__)
    out_max_abs = 0.0; out_conv_exact = true;
    return true;
#else
    const int H = 24, T = 4, dq = H * 128, dk = H * 384, dv = H * 192, dg = H * 64, dd = H, db = H * 3;
    const int fused_dim = dq + dk + dv + dg + dd + db;
    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 11223344u;
    auto rand_bf16 = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            float f = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * scale;
            uint32_t u; std::memcpy(&u, &f, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            v[i] = (uint16_t)(u >> 16);
        }
        return v;
    };

    auto h_fused = rand_bf16((size_t)T * fused_dim, 0.5f);
    auto h_qw = rand_bf16((size_t)dq * 4, 0.3f);
    auto h_kw = rand_bf16((size_t)dk * 4, 0.3f);
    auto h_vw = rand_bf16((size_t)dv * 4, 0.3f);
    auto h_qst = rand_bf16((size_t)dq * 3, 0.2f);
    auto h_kst = rand_bf16((size_t)dk * 3, 0.2f);
    auto h_vst = rand_bf16((size_t)dv * 3, 0.2f);
    auto h_onw = rand_bf16((size_t)dg, 1.0f);
    std::vector<float> h_A(H, -1.0f), h_bias(H, 0.2f), h_ssm((size_t)H * 64 * 128, 0.01f);

    __nv_bfloat16 *d_fused = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_d = nullptr, *d_b = nullptr;
    __nv_bfloat16 *d_qc = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_o = nullptr, *d_out_ref = nullptr, *d_out_fus = nullptr;
    __nv_bfloat16 *d_qw = nullptr, *d_kw = nullptr, *d_vw = nullptr, *d_onw = nullptr;
    __nv_bfloat16 *d_qst1 = nullptr, *d_kst1 = nullptr, *d_vst1 = nullptr, *d_qst2 = nullptr, *d_kst2 = nullptr, *d_vst2 = nullptr;
    __nv_bfloat16 *d_qh1 = nullptr, *d_qh2 = nullptr;
    float *d_A = nullptr, *d_bias = nullptr, *d_ssm1 = nullptr, *d_ssm2 = nullptr, *d_sh1 = nullptr, *d_sh2 = nullptr;

    auto ca = [](auto*& p, size_t n) { cudaMalloc(&p, n * sizeof(*p)); };
    ca(d_fused, T * fused_dim); ca(d_q, T * dq); ca(d_k, T * dk); ca(d_v, T * dv); ca(d_g, T * dg); ca(d_d, T * dd); ca(d_b, T * db);
    ca(d_qc, T * dq); ca(d_kc, T * dk); ca(d_vc, T * dv); ca(d_o, T * dg); ca(d_out_ref, T * dg); ca(d_out_fus, T * dg);
    ca(d_qw, dq * 4); ca(d_kw, dk * 4); ca(d_vw, dv * 4); ca(d_onw, dg);
    ca(d_qst1, dq * 3); ca(d_kst1, dk * 3); ca(d_vst1, dv * 3);
    ca(d_qst2, dq * 3); ca(d_kst2, dk * 3); ca(d_vst2, dv * 3);
    ca(d_qh1, T * dq * 3); ca(d_qh2, T * dq * 3);
    ca(d_A, H); ca(d_bias, H); ca(d_ssm1, H * 64 * 128); ca(d_ssm2, H * 64 * 128);
    ca(d_sh1, T * H * 64 * 128); ca(d_sh2, T * H * 64 * 128);

    cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_onw, h_onw.data(), h_onw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qst1, h_qst.data(), h_qst.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kst1, h_kst.data(), h_kst.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vst1, h_vst.data(), h_vst.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qst2, h_qst.data(), h_qst.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kst2, h_kst.data(), h_kst.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vst2, h_vst.data(), h_vst.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ssm1, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ssm2, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice);

    // Reference: split6 + sm86 conv + sm86 decode
    nc_split_6_bf16(d_fused, d_q, dq, d_k, dk, d_v, dv, d_g, dg, d_d, dd, d_b, db, T, 0);
    sm86::nc_gdp_conv_sm86({d_q, d_qc, d_qst1, d_qw, d_qh1}, {d_k, d_kc, d_kst1, d_kw, nullptr}, {d_v, d_vc, d_vst1, d_vw, nullptr}, T, H, 0);
    sm86::gdp::Args args{d_qc, d_kc, d_vc, d_d, d_b, d_A, d_bias, d_ssm1, d_o, T, H, -1e30f, d_sh1, d_g, d_onw, d_out_ref, 1e-5f, nullptr};
    sm86::nc_gdp_decode_sm86(args, 0);

    // Fused Wave32 GDP T=4
    hip_gdp::launch_hip_gdp_fused(d_fused, T, d_qst2, d_qw, d_kst2, d_kw, d_vst2, d_vw,
                                  d_A, d_bias, d_ssm2, d_onw, d_out_fus, H, -1e30f, 1e-5f,
                                  d_qh2, nullptr, nullptr, d_sh2, 0);
    cudaDeviceSynchronize();
    bool ok = (cudaGetLastError() == cudaSuccess);

    std::vector<uint16_t> o1(T * dg), o2(T * dg), qh1(T * dq * 3), qh2(T * dq * 3);
    cudaMemcpy(o1.data(), d_out_ref, o1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o2.data(), d_out_fus, o2.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(qh1.data(), d_qh1, qh1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(qh2.data(), d_qh2, qh2.size() * 2, cudaMemcpyDeviceToHost);

    double mabs = 0.0;
    for (size_t i = 0; i < o1.size(); ++i) {
        uint32_t u1 = (uint32_t)o1[i] << 16, u2 = (uint32_t)o2[i] << 16;
        float f1, f2; std::memcpy(&f1, &u1, 4); std::memcpy(&f2, &u2, 4);
        mabs = std::max(mabs, std::abs((double)f1 - f2));
    }
    out_max_abs = mabs;
    out_conv_exact = (qh1 == qh2);

    cudaFree(d_fused); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_d); cudaFree(d_b);
    cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_o); cudaFree(d_out_ref); cudaFree(d_out_fus);
    cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_onw);
    cudaFree(d_qst1); cudaFree(d_kst1); cudaFree(d_vst1); cudaFree(d_qst2); cudaFree(d_kst2); cudaFree(d_vst2);
    cudaFree(d_qh1); cudaFree(d_qh2); cudaFree(d_A); cudaFree(d_bias);
    cudaFree(d_ssm1); cudaFree(d_ssm2); cudaFree(d_sh1); cudaFree(d_sh2);

    return ok && out_max_abs <= 1e-2 && out_conv_exact;
#endif
}

}  // namespace strata::nemochonk
