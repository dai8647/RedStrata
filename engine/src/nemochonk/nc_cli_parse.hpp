// engine/src/nemochonk/nc_cli_parse.hpp - Unified CLI argument parsing, validation & usage help.
// Single source of truth for default values (read directly from NcEngineOpts / NcConfig structs).
#pragma once

#include "nc_config.hpp"
#include "nc_engine.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcCliArgs {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv;
    std::string eval_ppl_file, eval_logits_out;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false;
};

inline std::vector<int> parse_cli_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

inline void print_nc_usage(const char* version) {
    const NcEngineOpts d{};
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n\n"
        "Options:\n"
        "  --model DIR            HF checkpoint directory (params.json, tekken.json, consolidated-*.safetensors)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --dense-quant MODE     bf16 (default), fp8, q8, head, fp8+q8, fp8+head, q8+head, all, q8all\n"
        "                         Q6 presets: q6gdp, q6trunk, q6all (+ LM head)\n"
        "  --split-fast           Official sm86 split kernels and fixed routing (implies stable)\n"
        "  --split-early-cpu      Publish verified sparse decode batches to the CPU in one pass\n"
        "  --split-pipe           Pipeline fully resident split prefill with --graphs\n"
        "  --stage-min N          Stage cold MXFP4 experts on GPU for batches >= N (N >= 5)\n"
        "  --stage-batch N        Experts per staging slab (1..48, default %d)\n"
        "  --stage-warm N         Experimental frequency warmup from staging, changes placement\n"
        "  --cache-warm N         Live D2D swaps/layer/chunk (requires --stage-min; default %d)\n"
        "  --cache-budget N       Live async swaps per decode step (0..28; default %d)\n"
        "  --freeze-cache         Disable all promotions, including --stage-warm and --promote\n"
        "  --cpu-q8               AVX2 Q8 activations for split CPU experts\n"
        "  --expert-profile FILE  Static counts, one layer prefix and 512 counts per line\n"
        "  --route-trace FILE     Record nonresident layer top-k IDs\n"
        "  --fixed-slots N        Require N expert slots per MoE in paired static tests\n"
        "  --last-slots N         Override last device trunk slots on split-fast\n"
        "  --draft-slots N        Reserve N slots for the draft MoE on split-fast\n"
        "  --mtp-floor F          Stop before a draft with top-1 probability below F (0..1)\n"
        "  --reclaim-prefill      Reuse WY and staging space for decode-only trunk slots\n"
        "  --route-packet         Single D2H of routes and latent for split decode\n"
        "  --split-segments       Capture GDP mixer segments on partial split\n"
        "  --split-profile        Log split allocation details and collect timing counters\n"
        "  --stable               Fixed ordering for MoE and DSA (freeze placement for exact tests)\n"
        "  --placement MODE       auto, split, tp4 (official Nano only)\n"
        "  --tp-replicate-shared  1 or 0 for replicated or sharded shared experts\n"
        "  --mtp-drafts K         TP4 draft count, 1..5 (default %d)\n"
        "  --tp-wire TYPE         fp32 or bf16 collective wire precision\n"
        "  --tp-mx-q8 0|1         Q8 routed decode and verify (auto with q8all and Q6)\n"
        "  --tp-wy 0|1            Chunked GDP prefill for 64+ tokens\n"
        "  --tp-pack 0|1          Pack Q8 at normalization epilogues\n"
        "  --tp-pack-relu 0|1     Also pack Q8 at W1 (experimental)\n"
        "  --tp-parallel 0|1      Pin four parallel launch threads with --graphs\n"
        "  --tp-local 0|1         Fuse shared expert update and next readers\n"
        "  --tp-wide 0|1          Fuse FP32 T=1 butterfly and wide read\n"
        "  --tp-wide-verify 0|1   Also fuse FP32 verification up to 4 rows\n"
        "  --tp-rsag 0|1          Reduce-scatter and all-gather at 256+ prefill rows\n"
        "  --tp-pp-bf16 0|1       BF16 prefill for chunks above 6 rows\n"
        "  --tp-stripes N         Prefill CTAs, 16, 32 or 64\n"
        "  --graphs               Full-resident CUDA graph decode and verify, implies --stable\n"
        "  --gpus N               Number of GPUs (1 to 8, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (keeps all dense/KV on GPU0, MoE tier on ID)\n"
        "  --peer-direct 0|1      Direct PCIe mapped-flag signal for --peer-device (default: env STRATA_PEER_DIRECT_SIGNAL)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: %d)\n"
        "  --chunk N              Prefill chunk size (default: %d)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: %.2f)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: %d, 0 = off)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: %d)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: %d)\n"
        "  --mtp-depth K          Alias for --mtp-drafts, split supports 1..3\n"
        "  --draft-vocab N        FR-Spec JA-protected draft lm_head rows (0=full, e.g. 32768 or 49152)\n"
        "  --suffix-draft 0|1     Enable SuffixDecoding VRAM-0 CPU hybrid drafter (default: %d)\n"
        "  --suffix-min-match N   Minimum suffix match length for --suffix-draft (default: %d)\n"
        "  --async-route 0|1      Zero-bubble async route pipeline (default: %d)\n"
        "  --specter 0|1          Specter cost-model online dynamic MTP depth K* & floor (default: %d)\n"
        "  --evict-adaptive-k [0|1] Phase 2 EVICT MoE cost-aware adaptive verification length (default: %d)\n"
        "  --evict-profile-steps N  EVICT warmup profiling steps (default: %d)\n"
        "  --moe-spac [0|1]       Phase 2 MoE-SpAc verification-window cache & dispatch (default: %d)\n"
        "  --sp-moe [0|1]         Phase 2 SP-MoE 3-way Hot/DMA/CPU overlap (default: %d)\n"
        "  --hybrimoe [0|1]       Phase 2 HybriMoE descending load scheduling (default: %d)\n"
        "  --psr-mode MODE        Phase 2 PSR prefetch control: off|exact|steered (default: off)\n"
        "  --eat-enable [0|1]     Phase 2 EAT entropy-driven early thinking exit (default: %d)\n"
        "  --eat-var-thresh F     EAT EMA variance threshold (default: %.3f)\n"
        "  --eat-min-think-tokens N EAT minimum thinking tokens before probe (default: %d)\n"
        "  --cecar-evict [0|1]    Phase 2B CECAR ML-feature eviction (default: %d)\n"
        "  --cecar-prune-thresh F Phase 2B CECAR opt-in cold pruning weight threshold (default: %.2f)\n"
        "  --mti-enable [0|1]     Phase 2B MTI sparse entropy-triggered CFG (default: %d)\n"
        "  --mti-entropy-thresh F MTI entropy trigger threshold in nats (default: %.2f)\n"
        "  --mti-gamma F          MTI CFG scale gamma (default: %.2f)\n"
        "  --mti-max-fire-rate F  MTI fire-rate throttle cap (default: %.2f)\n"
        "  --cusum-internal-guard [0|1] Phase 2B LoopBench internal-state CUSUM guard (default: %d)\n"
        "  --cusum-thresh F       CUSUM alarm threshold (default: %.1f)\n"
        "  --fuse-ops 0|1         Enable B-1 fused wide_write_read_rmsnorm + zero-copy add_rmsnorm (default: %d)\n"
        "  --apto-steal 0|1       Enable Stage 4 Apto Deque self-adaptive GPU work-stealing (default: %d)\n"
        "  --apto-min-cold N      Min cold experts on T>=3 to trigger Apto GPU stealing (default: %d)\n"
        "  --kv-quant MODE        Phase 3 DSA KV format: bf16 (default) or tq4 (TurboQuant 4-bit, 4x smaller KV)\n"
        "  --quest-pages 0|1      Phase 3 Quest 64-tok page-pruned DSA indexer for >8K long context (default: %d)\n"
        "  --lsa-enable [0|1]     Phase 3 Step 8 LongCat Sparse Attention (LSA-16 Sink + distant + SWA, default: %d)\n"
        "  --lsa-sink-tokens N    LSA pinned head sink tokens (default: %d)\n"
        "  --lsa-swa-tokens N     LSA pinned recent SWA tokens (default: %d)\n"
        "  --lsa-cli-depth N      LSA Cross-Layer Indexing group size on MTP verify (1=off, 2=share, default: %d)\n"
        "  --idx-k-quant MODE     IndexServe K_index format: bf16 (default) or int8 (halves K_index VRAM)\n"
        "  --idx-k-host-offload [0|1] IndexServe page-level Host-RAM backing for K_index (default: %d)\n"
        "  --idx-k-vram-pages N   Optional VRAM hot-page budget when --idx-k-host-offload is set (default: %d)\n"
        "  --min-experts-vram-gib F Hard assertion floor protecting Experts VRAM budget in GiB (default: %.1f)\n"
        "  --expert-quant MODE    Phase 4 MoE expert format: mxfp4 (default), qtip3_vram_mxfp4_ram, qtip3, qtip2_vram_mxfp4_ram, qtip2\n"
        "  --qtip-sidecar FILE    Path to .ncqtip (NCQTIP01/02) sidecar file for --expert-quant\n"
        "  --prquant-manifest FILE Phase 3 Step 9 PRQuant C->C+k gather manifest (JSON/PRQMXFP4; empty=off)\n"
        "  --trunk-override FILE  Optional compact GGUF overriding matching trunk tensors (GGUF base only)\n"
        "  --prefix-cache-slots N Host-RAM hybrid prefix cache slots in --serve (default: %d, 0=off)\n"
        "  --prefix-cache-max-mb M Host-RAM hybrid prefix cache budget in MiB (default: %d)\n"
        "  --eval-ppl FILE        Compute teacher-forced NLL/PPL on raw text file\n"
        "  --eval-logits-out FILE Dump per-token top-512 (id, logprob) binary for exact KL divergence\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --cvec FILE            Project wide residual streams using an NCV1 basis\n"
        "  --cvec-scale F         Multiply per-direction strengths (default: 1.0)\n"
        "  --cvec-layers A B      Inclusive block range (default: all blocks)\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --version              Print version\n",
        version,
        d.stage_batch, d.cache_warm, d.cache_budget, d.mtp_depth,
        d.max_ctx, d.max_chunk, d.vram_reserve_gib, d.promote_thresh,
        (int)d.shortcut_overlap, (int)d.load_mtp, (int)d.suffix_draft,
        d.suffix_min_match, (int)d.async_route, (int)d.specter_depth,
        (int)d.evict.adaptive_k, d.evict.profile_steps, (int)d.spac.enabled,
        (int)d.sp_hybri.sp_moe, (int)d.sp_hybri.hybrimoe,
        (int)d.eat.enabled, d.eat.var_thresh, d.eat.min_think_tokens,
        (int)d.cecar.evict_ml, d.cecar.prune_thresh,
        (int)d.mti.enabled, d.mti.entropy_thresh, d.mti.gamma, d.mti.max_fire_rate,
        (int)d.cusum.internal_guard, d.cusum.thresh,
        (int)d.fuse_ops, (int)d.apto_steal, d.apto_min_cold,
        (int)d.quest_pages, (int)d.lsa.lsa_enable, d.lsa.sink_tokens,
        d.lsa.swa_tokens, d.lsa.cli_depth,
        (int)d.lsa.idx_k_host_offload, d.lsa.idx_k_vram_pages, d.lsa.min_experts_vram_gib,
        d.prefix_cache_slots, d.prefix_cache_max_mb);
}

// Returns true if execution should continue; false if caller should exit with `exit_code`.
inline bool parse_nc_cli(int argc, char** argv, const char* version, NcCliArgs& cli, int& exit_code) {
    exit_code = 0;
    auto& opts = cli.opts;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto toggle = [&](auto& field) {
            auto v = nx();
            if (v != "0" && v != "1") { std::fprintf(stderr, "%s expects 0 or 1\n", a.c_str()); std::exit(1); }
            field = (v == "1");
        };
        auto opt_flag = [&](bool& field) {
            if (i + 1 < argc && (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                field = (std::string(argv[++i]) == "1");
            } else {
                field = true;
            }
        };

        if (a == "--help" || a == "-h") { print_nc_usage(version); exit_code = 0; return false; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", version); exit_code = 0; return false; }
        else if (a == "--info") cli.do_info = true;
        else if (a == "--dense-quant") opts.dense_quant = nx();
        else if (a == "--split-fast") opts.split_fast = true;
        else if (a == "--split-early-cpu") opts.split_early_cpu = true;
        else if (a == "--split-pipe") opts.split_pipe = true;
        else if (a == "--stage-min") opts.stage_min = std::stoi(nx());
        else if (a == "--stage-batch") opts.stage_batch = std::stoi(nx());
        else if (a == "--stage-warm") opts.stage_warm = std::stoi(nx());
        else if (a == "--cache-warm") opts.cache_warm = std::stoi(nx());
        else if (a == "--cache-budget") opts.cache_budget = std::stoi(nx());
        else if (a == "--freeze-cache") opts.freeze_cache = true;
        else if (a == "--cpu-q8") opts.cpu_q8 = true;
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--route-trace") opts.route_trace = nx();
        else if (a == "--fixed-slots") opts.fixed_slots = std::stoi(nx());
        else if (a == "--last-slots") opts.last_slots = std::stoi(nx());
        else if (a == "--draft-slots") opts.draft_slots = std::stoi(nx());
        else if (a == "--mtp-floor") opts.mtp_floor = std::stof(nx());
        else if (a == "--reclaim-prefill") opts.reclaim_prefill = true;
        else if (a == "--route-packet") opts.route_packet = true;
        else if (a == "--split-segments") opts.split_segments = true;
        else if (a == "--split-profile") opts.split_profile = true;
        else if (a == "--stable") opts.stable = true;
        else if (a == "--placement") opts.placement = nx();
        else if (a == "--tp-wire") opts.tp_wire = nx();
        else if (a == "--tp-mx-q8") toggle(opts.tp_mx_q8);
        else if (a == "--tp-wy") toggle(opts.tp_wy);
        else if (a == "--tp-pack") toggle(opts.tp_pack);
        else if (a == "--tp-pack-relu") toggle(opts.tp_pack_relu);
        else if (a == "--tp-parallel") toggle(opts.tp_parallel);
        else if (a == "--tp-wide-verify") toggle(opts.tp_wide_verify);
        else if (a == "--tp-local") toggle(opts.tp_local);
        else if (a == "--tp-wide") toggle(opts.tp_wide);
        else if (a == "--tp-rsag") toggle(opts.tp_rsag);
        else if (a == "--tp-pp-bf16") toggle(opts.tp_pp_bf16);
        else if (a == "--tp-replicate-shared") toggle(opts.tp_replicate_shared);
        else if (a == "--tp-stripes") opts.tp_stripes = std::stoi(nx());
        else if (a == "--graphs") opts.graphs = opts.stable = true;
        else if (a == "--bench") cli.do_bench = true;
        else if (a == "--serve") cli.do_serve = true;
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") cli.chat_msg = nx();
        else if (a == "--system") cli.system_msg = nx();
        else if (a == "--reasoning") cli.reasoning_effort = nx();
        else if (a == "--prompt") cli.prompt_txt = nx();
        else if (a == "--ids") cli.ids_csv = nx();
        else if (a == "--gen") cli.gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") cli.num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") opts.gpu_ids = parse_cli_csv_ints(nx());
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::atoi(nx().c_str());
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") cli.temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") cli.top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") cli.min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") cli.top_k = std::atoi(nx().c_str());
        else if (a == "--seed") cli.seed = std::stoull(nx().c_str());
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-depth" || a == "--mtp-drafts") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--draft-vocab") opts.draft_vocab = std::atoi(nx().c_str());
        else if (a == "--suffix-draft") opts.suffix_draft = (std::atoi(nx().c_str()) != 0);
        else if (a == "--suffix-min-match") opts.suffix_min_match = std::atoi(nx().c_str());
        else if (a == "--async-route") opts.async_route = (std::atoi(nx().c_str()) != 0);
        else if (a == "--specter") opts.specter_depth = (std::atoi(nx().c_str()) != 0);
        // Phase 2 / 2B / 3 options
        else if (a == "--evict-adaptive-k") opt_flag(opts.evict.adaptive_k);
        else if (a == "--evict-profile-steps") opts.evict.profile_steps = std::max(4, std::atoi(nx().c_str()));
        else if (a == "--moe-spac") opt_flag(opts.spac.enabled);
        else if (a == "--sp-moe") opt_flag(opts.sp_hybri.sp_moe);
        else if (a == "--hybrimoe") opt_flag(opts.sp_hybri.hybrimoe);
        else if (a == "--psr-mode") {
            std::string m = nx();
            if (m == "exact") opts.psr.mode = PsrMode::Exact;
            else if (m == "steered") opts.psr.mode = PsrMode::Steered;
            else if (m == "off" || m == "0") opts.psr.mode = PsrMode::Off;
            else { std::fprintf(stderr, "--psr-mode expects off|exact|steered\n"); exit_code = 2; return false; }
        }
        else if (a == "--eat-enable") opt_flag(opts.eat.enabled);
        else if (a == "--eat-var-thresh") opts.eat.var_thresh = std::strtof(nx().c_str(), nullptr);
        else if (a == "--eat-min-think-tokens") opts.eat.min_think_tokens = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--cecar-evict") opt_flag(opts.cecar.evict_ml);
        else if (a == "--cecar-prune-thresh") opts.cecar.prune_thresh = std::max(0.0f, std::strtof(nx().c_str(), nullptr));
        else if (a == "--cache-bias") opts.cache_bias = std::max(0.0f, std::strtof(nx().c_str(), nullptr));
        else if (a == "--mti-enable") opt_flag(opts.mti.enabled);
        else if (a == "--mti-entropy-thresh") opts.mti.entropy_thresh = std::strtof(nx().c_str(), nullptr);
        else if (a == "--mti-gamma") opts.mti.gamma = std::strtof(nx().c_str(), nullptr);
        else if (a == "--mti-max-fire-rate") opts.mti.max_fire_rate = std::clamp(std::strtof(nx().c_str(), nullptr), 0.0f, 1.0f);
        else if (a == "--cusum-internal-guard") opt_flag(opts.cusum.internal_guard);
        else if (a == "--cusum-thresh") opts.cusum.thresh = std::max(0.5f, std::strtof(nx().c_str(), nullptr));
        else if (a == "--fuse-ops") opts.fuse_ops = (std::atoi(nx().c_str()) != 0);
        else if (a == "--apto-steal") opts.apto_steal = (std::atoi(nx().c_str()) != 0);
        else if (a == "--apto-min-cold") opts.apto_min_cold = std::atoi(nx().c_str());
        else if (a == "--kv-quant") opts.kv_quant = nx();
        else if (a == "--quest-pages") opts.quest_pages = (std::atoi(nx().c_str()) != 0);
        else if (a == "--lsa-enable") opt_flag(opts.lsa.lsa_enable);
        else if (a == "--lsa-sink-tokens") opts.lsa.sink_tokens = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--lsa-swa-tokens") opts.lsa.swa_tokens = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--lsa-cli-depth") opts.lsa.cli_depth = std::clamp(std::atoi(nx().c_str()), 1, 2);
        else if (a == "--idx-k-quant") opts.lsa.idx_k_quant = nx();
        else if (a == "--idx-k-host-offload") opt_flag(opts.lsa.idx_k_host_offload);
        else if (a == "--idx-k-vram-pages") opts.lsa.idx_k_vram_pages = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--min-experts-vram-gib") opts.lsa.min_experts_vram_gib = std::max(0.0, std::strtod(nx().c_str(), nullptr));
        else if (a == "--expert-quant") opts.expert_quant = nx();
        else if (a == "--qtip-sidecar") opts.qtip_sidecar = nx();
        else if (a == "--prquant-manifest") opts.prquant_manifest = nx();
        else if (a == "--trunk-override") opts.trunk_override = nx();
        else if (a == "--prefix-cache-slots") opts.prefix_cache_slots = std::atoi(nx().c_str());
        else if (a == "--prefix-cache-max-mb") opts.prefix_cache_max_mb = std::atoi(nx().c_str());
        else if (a == "--eval-ppl") cli.eval_ppl_file = nx();
        else if (a == "--eval-logits-out") cli.eval_logits_out = nx();
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--cvec") opts.cvec_file = nx();
        else if (a == "--cvec-scale") {
            auto value = nx();
            char* end = nullptr;
            opts.cvec_scale = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end || !std::isfinite(opts.cvec_scale)) {
                std::fprintf(stderr, "--cvec-scale expects a finite number\n");
                exit_code = 2;
                return false;
            }
        }
        else if (a == "--cvec-layers") {
            auto index = [](const std::string& v, int& out) {
                auto end = v.data() + v.size();
                auto r = std::from_chars(v.data(), end, out);
                return r.ec == std::errc{} && r.ptr == end && out >= 0;
            };
            if (!index(nx(), opts.cvec_first) || !index(nx(), opts.cvec_last) ||
                opts.cvec_first > opts.cvec_last) {
                std::fprintf(stderr, "--cvec-layers expects 0 <= A <= B\n");
                exit_code = 2;
                return false;
            }
        }
        else if (a == "--pp") cli.pp_csv = nx();
        else if (a == "--tg") cli.bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") cli.bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_nc_usage(version); exit_code = 2; return false; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_nc_usage(version);
        exit_code = 2;
        return false;
    }
    if (cli.num_gpus_flag > 0) {
        opts.gpu_ids.clear();
        for (int g = 0; g < cli.num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }
    return true;
}

}  // namespace strata::nemochonk
