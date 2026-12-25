# RedStrata

**AMD Radeon RDNA3 (`gfx1101` / RX 7800 XT 16 GB) Specialized Fork & HIP Port of [Strata](https://github.com/Niko1221/Strata)**

> **Mistral 5 NemoChonk-Nano 95B-A7B (`MXFP4_MOE`) at 51.6 tok/s (Japanese cold) / 53.1 tok/s (warm)**, **Qwen4-35B-A3B at 84–116 tok/s**, and **Swift-Qwen3.8-Flash-Next (83.6 GB) at 41.2 tok/s** — all running locally on a single **16 GB AMD RX 7800 XT (`gfx1101`) + 96 GB DDR4-2666 RAM (Windows 11 / ROCm HIP)**.

---

## Overview / 概要

**RedStrata** brings AMD RDNA3 (`gfx1101`) native HIP support, low-level RDNA3 kernel optimizations, and Windows WDDM tuning to three frontier sparse-MoE model families on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) and [alesha-pro/Strata (`mistral5-nano-sm86`)](https://github.com/alesha-pro/Strata):

1. **Mistral 5 NemoChonk-Nano-95B-A7B (`strata-nemochonk`) — First AMD HIP Port & RDNA3 Acceleration**
   - Ported the CUDA-only `strata-nemochonk` engine (`sm_86`) to AMD HIP (`gfx1101`, Wave32, ROCm 10.2) with full GGUF (`MXFP4_MOE` + built-in `blk.40` MTP) support.
   - Achieved a **2.54× end-to-end speedup** (`20.34 → 51.65 tok/s` Japanese Turn-1 cold / `53.12 tok/s` warm) via Windows WDDM doorbell kicks, non-paging VRAM reserve discovery, 3-kernel `split_hot`, RDNA3 native `v_dot2_f32_bf16` + 1 KiB LDS `bf16x2` LUT, 4-row AVX2 Q8 cold-expert kernels, `Q4_H64` FWHT dense quant modes, and mathematically exact `temperature > 0` speculative sampling (`44.9–47.0 tok/s` at `temp=0.7`).
   - Includes a zero-dependency OpenAI-compatible HTTP server ([serve/nemochonk_server.py](serve/nemochonk_server.py)) with streaming SSE, exact Tekken v15 tokenization, and `[THINK]...[/THINK]` → `reasoning_content` separation.
2. **Qwen4-35B-A3B (`q4_lite` / Unbound / ja-fixed) — RX 7800 XT (`gfx1101`) Optimization Fork**
   - Enabled `Rdna23Card::Rx7800Xt` (`gfx1101`) RDNA3 optimization paths (`STRATA_RDNA23`, `STRATA_RDNA3_MMVQ_DPP`, `STRATA_APEX_SPLIT`), preserved full MTP vocabulary for Japanese acceptance, and calibrated a custom RX 7800 XT `hipBLASLt 100500` tuning table (`0` prefill fallbacks, up to **7.59×** GEMM speedup).
   - Achieved **84.7 tok/s** (JA Thinking), **97.3 tok/s** (Python Code), **1,912.5 tok/s** prefill (4.6K), **99.6–116.3 tok/s** warm cache, and **83.9 tok/s** decode even at **41K context** (`1,667.4 tok/s` prefill).
3. **Swift-Qwen3.8-Flash-Next (`IQ3_S`, 83.55 GB) — 16 GB Hybrid Acceleration**
   - Unified multi-geometry dispatcher (`tools/strata_dispatcher.cpp`) serving both `q4_lite` and `flash_next` from a single binary + shared ROCm DLLs, delivering **41.2 tok/s** sustained decode on 16 GB VRAM + 96 GB RAM.

---

## Testbed Hardware & Software / 検証環境

| Component | Spec |
| :--- | :--- |
| **GPU** | AMD Radeon RX 7800 XT 16 GB (`gfx1101`, RDNA3, 60 CU, Wave32, 624 GB/s) |
| **CPU** | AMD Ryzen 5 5500 (6C / 12T Zen 3, AVX2 + FMA) |
| **RAM** | 96 GiB DDR4-2666 Dual-Channel (~30 GB/s) |
| **Motherboard / PCIe** | ASUS TUF GAMING A520M-PLUS (**PCIe 3.0 x16**, ~12 GB/s) |
| **OS & Toolchain** | Windows 11, TheRock ROCm `10.2.0` (`device-gfx1101`, Clang 24), MSVC `14.44`, CMake + Ninja |

---

## Benchmarks / 速度計測結果

### 1. Mistral 5 NemoChonk-Nano-95B-A7B-Heretic (`MXFP4_MOE`, 51.4 GiB GGUF)

Model: `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF` (native untouched MXFP4 experts + Q8_0 trunk + built-in `blk.40` MTP + DSA indexer). All unit tests pass **25/25** (`cos=1.0000000`, `exact=1`).

#### Optimization Progression (RX 7800 XT 16 GB + 96 GB RAM)

| Stage | `--bench` (`pp 512` / `tg 256`) | Japanese 512 tok (Turn-1 Cold) | Key Change |
| :--- | :---: | :---: | :--- |
| 0. Initial HIP port (BF16 dense, no MTP) | `20.34 tok/s` | — | `hip_compat/` Wave32 + `sudot4` DP4A port |
| 1. + GGUF `q6all` + `blk.40` MTP + Q6 GDP | `27.71 tok/s` | — | Dense VRAM `6.04 → 4.01 GiB` (+25 slots/layer) |
| 2. + Tuning (`--cpu-threads 6`, `--draft-slots 256`) | `30.58 tok/s` | — | 6 physical Zen 3 cores beat 12 SMT threads |
| 3. + **Windows WDDM HIP doorbell kick** | `36.80 tok/s` | — | `(void)hipStreamQuery()` restores GPU/CPU overlap (**+39.4%**) |
| 4. + GGUF `mtp_shortcut_moe=true` | `39.15 tok/s` (`pp 107.2`) | `31.10 tok/s` | Fixes GGUF `blk.40` draft graph |
| 5. + **WDDM non-paging reserve (`--vram-reserve-gb 3.0`)** | `47.59 tok/s` | `40.63 tok/s` | Eliminates silent WDDM system-RAM spill (`split_hot` `3,141 → 1,289 ms`) |
| 6. + **3-kernel `split_hot`** (zero memset, `T=1` fast path) | `47.44 tok/s` | `42.57 tok/s` | 6 → 3 kernels on `T=1`, fused `coalesce+map` |
| 7. + **RDNA3 `v_dot2_f32_bf16` + 1 KiB LDS LUT** | **`48.94 tok/s`** (`pp 131.1`) / **`53.12 tok/s`** (warm Rep 3) | **`49.77 tok/s`** (`floor=0.60`, `q6all`) | 50 → 8 ALU ops per 8 MXFP4 weights (`split_hot` **-26.7%**, `pp` **+22.3%**) |
| 8. + **`Q4_H64` FWHT dense quant (`q4mix` / `q4all`)** | **`52.28 tok/s`** (`q4mix`, `pp 134.9`) | **`51.65 tok/s`** (`q4all`, 9.89s) | Frees up to `-0.95 GiB` VRAM → `95–97/512` slots/layer |
| 9. + **Exact `temp > 0` Speculative Sampling** (`temp=0.7`, `q6all`) | — | **`44.92 tok/s`** (CLI) / **`46.98 tok/s`** (HTTP API) | Exact Leviathan rejection sampling preserves MTP at `temp=0.7` |

#### Dense Quantization Modes (`RESERVE=3.0`, `--draft-slots 256`, `--mtp-floor 0.60` for JA)

| `--dense-quant` | Dense VRAM | VRAM Slots / MoE | `--bench` Rep 2 (`pp` / `tg`, MTP acc) | Japanese 512 tok Cold (MTP acc) | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`q6all`** | `4.01 GiB` | `86 / 512` | `131.09` / `48.94 tok/s` (72.9%) | `49.77 tok/s` (**69.1%**) | **Highest precision (production default)** |
| **`q4mix`** (GDP/FFN Q4 + Head Q6) | `3.43 GiB` | `93 / 512` | `133.09` / **`52.28 tok/s`** (**76.0%**) | `48.77 tok/s` (54.5%) | Fastest English / Code + high acc |
| **`q4mix+`** (DSA/Latent Q4 + Head Q6) | `3.24 GiB` | `95 / 512` | `134.25` / `50.39 tok/s` (68.6%) | **`50.63 tok/s`** (64.0%) | Best JA speed/precision balance |
| **`q4all`** (GDP/FFN/Head Q4) | `3.25 GiB` | `95 / 512` | `134.33` / `50.47 tok/s` (65.0%) | **`51.65 tok/s`** (61.1%, 9.89s) | Fastest Japanese cold decode |
| `q4full` (All except Router/Indexer Q4) | `3.06 GiB` | `97 / 512` | **`134.88`** / `51.82 tok/s` (65.8%) | `51.27 tok/s` (54.1%) | Minimum Dense VRAM |

---

### 2. Qwen4-35B-A3B (`q4_lite` / `Uncensored-ja-fixed` & `Unbound-Q4_K_M-Paired`)

Full A/B report: [docs/FORK_BENCH_REPORT_QWEN4.md](docs/FORK_BENCH_REPORT_QWEN4.md) | Fork patch: [patches/strata-qwen4-flashnext-gfx1101.patch](patches/strata-qwen4-flashnext-gfx1101.patch)

#### Deterministic A/B (`temperature=0.0`, `--max-context 65536`)

| Prompt | Baseline (`0.1.76`) PP / Dec | RedStrata (`gfx1101` RDNA23 + LT) PP / Dec | Gain |
| :--- | ---: | ---: | ---: |
| **P1 Japanese Thinking** (55 pt / 384 ct) | `107.2` / `76.3 tok/s` | **`117.5`** / **`84.7 tok/s`** | **Dec +11.0%** / PP +9.6% |
| **P2 Python Code** (59 pt / 512 ct) | `99.6` / `90.8 tok/s` | `98.9` / **`97.3 tok/s`** | **Dec +7.2%** |
| **P3 Long Prefill** (4,679 pt) | `1,631.8` / `60.7 tok/s` | **`1,912.5`** / **`71.5 tok/s`** | **PP +17.2%** / **Dec +17.8%** |
| **P4 Japanese Prose** (64 pt) | `99.6` / `77.3 tok/s` | **`102.2`** / **`84.0 tok/s`** | **Dec +8.7%** |
| **Warm Cache 2nd Turn** (P1 / P2 / P4) | — | **`99.6` / `108.6` / `116.3 tok/s`** | — |
| **Long Context Live (41K ctx, Unbound)** | — | **`1,667.4 tok/s`** PP (32.7K fresh) / **`83.9 tok/s`** Dec | `79/96` MTP acc |

---

### 3. Swift-Qwen3.8-Flash-Next (`IQ3_S`, 83.55 GB GGUF)

| Metric | Value (`build-hip-fork-gfx1101`, 16 GB VRAM + 42.1 GiB pinned RAM) |
| :--- | :--- |
| **Decode** | **`41.2 tok/s`** (`60/96` MTP drafts accepted, 0 GB disk spill) |
| **Short Prefill (80 pt)** | `63.9 tok/s` (with `gfx1101` hipBLASLt tuning table) |
| **Context** | `65,536` (`--kv k8v4`, `--pcie-frac 0.35`, `--vram-reserve-mib 1152`) |

---

## Key AMD RDNA3 / Windows WDDM Engineering Findings / 主な技術的知見

1. **Windows WDDM HIP Doorbell Kick (`+39.4%`)**: On Windows WDDM ROCm, `hipStream` submissions are batched in user-mode queues until a flush/sync, preventing GPU `split_hot` and CPU cold-expert workers from overlapping. Calling `(void)hipStreamQuery(stream)` right after launching `split_hot` and `copy_stream` promotions rings the hardware doorbell immediately and restores full GPU/CPU overlap.
2. **Windows WDDM Silent VRAM Paging Cliff (`+23–34%`)**: On a 16 GB RX 7800 XT under Windows 11, leaving only `0.85 GiB` reserve (`free ≈ 169 MiB`) causes WDDM to silently demote part of the expert pool to system RAM over PCIe 3.0, slashing `split_hot` from `~250 GB/s` down to `~36 GB/s` (`3,141 ms → 1,289 ms`). Raising `--vram-reserve-gb 3.0` (`used ≤ ~14.6 GB`) eliminates paging completely.
3. **RDNA3 Native `v_dot2_f32_bf16` + 1 KiB LDS `bf16x2` LUT (`-26.7%` MoE kernel, `+22.3%` prefill)**: Replacing emulated `prmt.b32` + scalar `fmaf` MXFP4 unpacking (~50 ALU ops per 8 weights) with a 256-entry `bf16x2` LDS lookup table (`1 KiB`) + native RDNA3 `v_dot2_f32_bf16` cuts the inner loop to 8 instructions with exact BF16×BF16→FP32 parity (`cos=1.0000000`).
4. **3-Kernel `split_hot` on `T=1`**: For single-token decode, top-10 router outputs are guaranteed unique; eliminating `cudaMemsetAsync`, `coalesce`, and `map_tiles` drops `split_hot` from 6 kernels to 3 (`gemv_split1<w1>`, `gemv_split1<w2>`, `reduce_split`).
5. **Exact `temperature > 0` Speculative Sampling**: Verifying greedy MTP drafts (`q(d)=1`) with Leviathan rejection probability `p_target(d)` and residual sampling `p_target(x)/(1 - p_target(d))` preserves mathematically identical target sampling while keeping `45–47 tok/s` at `temperature=0.7`.

---

## Build & Run (`strata-nemochonk` on Windows ROCm 10.2 / `gfx1101`)

### Prerequisites
- Windows 10/11 + AMD Adrenalin driver supporting ROCm 10.2 (`gfx1101` / RDNA3)
- Visual Studio 2022 Build Tools (`MSVC 14.44+`), CMake, Ninja
- Python venv with TheRock ROCm SDK (`rocm[libraries,devel,device-gfx1101]`)

### Build
Edit the paths at the top of [build_hip_gfx1101.bat](build_hip_gfx1101.bat) (`VS_VCVARS`, `ROCM_SDK`) and run:
```bat
build_hip_gfx1101.bat
```
Verify unit tests (all 25/25 should PASS):
```powershell
$env:ROCBLAS_TENSILE_LIBPATH = "<ROCM_SDK>\bin\rocblas\library"
.\build-hip-gfx1101\nc_unit_test.exe
```

### Run OpenAI-Compatible HTTP Server (`:8080`)
Copy [configs/strata-nemochonk-95b-heretic.json](configs/strata-nemochonk-95b-heretic.json), fill in your model & ROCm paths, and run:
```powershell
python serve/nemochonk_server.py --engine strata --config configs/strata-nemochonk-95b-heretic.json --port 8080
```

---

## Repository Structure

- `engine/` — Complete buildable AMD HIP (`gfx1101`) `strata-nemochonk` C++/HIP source (`hip_compat/`, `v_dot2_f32_bf16`, 3-kernel `split_hot`, 4-row AVX2 Q8, `Q4_H64`, exact `temp > 0` speculative sampling)
- `serve/nemochonk_server.py` — Zero-dependency OpenAI-compatible HTTP server (SSE streaming, Tekken v15 tokenization, `reasoning_content`)
- `patches/strata-qwen4-flashnext-gfx1101.patch` — Complete RX 7800 XT (`gfx1101`) patch set for `Qwen4-35B` (`q4_lite`) & `Swift-Qwen3.8-Flash-Next` (`STRATA_RDNA23`, `STRATA_RDNA3_MMVQ_DPP`, `STRATA_APEX_SPLIT`, multi-geometry dispatcher)
- `configs/` — Sanitized example configs for NemoChonk-95B, Qwen4-35B-Unbound, and Swift-Qwen3.8-Flash-Next
- `docs/FORK_BENCH_REPORT_QWEN4.md` — Detailed Qwen4-35B RX 7800 XT A/B benchmark report
- `build_hip_gfx1101.bat` — Windows ROCm 10.2 HIP build script for `gfx1101`

---

## Credits & Upstream

Built on top of the incredible work by:
- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — Strata hybrid MoE engine
- **[alesha-pro/Strata (`mistral5-nano-sm86`)](https://github.com/alesha-pro/Strata)** — Original CUDA `strata-nemochonk` engine
- **[synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF)** — MXFP4_MOE GGUF with intact `blk.40` MTP & DSA indexer

See [LICENSE](LICENSE).


### Phase 1+2: JA-Protected FR-Spec + Zero-Bubble Async Route Pipeline (2026-12-19)

Added three lossless decode optimizations for `strata-nemochonk` on AMD RX 7800 XT 16 GB (`gfx1101`, Windows 11 WDDM / ROCm 10.2, precision-first `q6all`):

- **JA-Protected FR-Spec (`--draft-vocab 49152`)**: Tekken v15 places `12,107 / 17,261` (70%) of Japanese/CJK tokens in the upper ID half `[131072..262143)`. Instead of naive prefix truncation, RedStrata packs a 49,152-row Q6 draft `lm_head` (`117 MiB`, 1 expert slot cost) protecting **100% of Japanese/CJK (`17,261`), partial UTF-8 (`2,340`), special/bytes (`1,256`), plus top-28,295 ASCII/Code tokens**. Target verification always uses the full 262,144-row `output_w` (mathematically lossless). Cuts draft time by **~46%**.
- **Zero-Bubble Async Route Pipeline (`--async-route 1`)**: Eliminates the per-layer GPU idle bubble after `ahead::publish` by polling prior admissions first, recording a timing-disabled `route_ev`, and immediately enqueueing `split_hot + GDP/DSA mixer + shared_w1/w2` on `g.stream` before waiting on `route_ev` to dispatch CPU cold experts.
- **Opt-in SuffixDecoding (`--suffix-draft 1`) & Specter Dynamic `K*` (`--specter 1`)**: Zero-VRAM CPU 3-gram suffix drafter with lazy batched `run_mtp_batch` KV catchup, plus rolling VRAM-hit-rate `K*` cap (`+12.1%` on cold `--bench` Rep 1: `38.90 -> 43.61 tok/s`).

| Workload (`q6all`, 512 tok, RX 7800 XT 16 GB + DDR4-2666) | Baseline (`v0.1.83`) | + FR-Spec 48K + AsyncRoute | Gain |
|---|---:|---:|---:|
| Japanese History (`temp=0.0`, `--mtp-floor 0.60`) | 42.57 tok/s | **50.56 tok/s** | **+18.8%** |
| Japanese History (`temp=0.7`, exact speculative sampling) | 40.97 tok/s | **47.86 tok/s** | **+16.8%** |
| Python Code Refactoring (`temp=0.0`, `--mtp-floor 0.50`) | 42.34 tok/s | **48.02 tok/s** | **+13.4%** |
| `--bench --pp 512 --tg 256` Cold Rep 1 (`+ --specter 1`) | 36.35 tok/s | **43.61 tok/s** | **+20.0%** |


#### Qwen4-35B-A3B-Unbound L3-Resident JA-48K Draft Vocab (`--mtp-draft-vocab`)

Replacing the stock 55,000-token (`60.4 MiB`) draft head with a **49,152-token (`54.0 MiB` Q4_0)** Japanese-protected shortlist (100% kana `5,662` + partial UTF-8 `816` + top-20,098 kanji + top-22,000 ASCII) fits comfortably inside the RX 7800 XT's **64 MiB Infinity Cache (L3)** and adds +6 VRAM expert slots (`4,849 -> 4,855`):

| Qwen4-35B-Unbound (`Q4_K_M-Paired`, 512 tok E2E) | 55K (`60.4 MiB`) | **L3 JA-48K (`54.0 MiB`)** | Gain |
|---|---:|---:|---:|
| Japanese History (`temp=0.0`) | 67.96 tok/s | **70.79 tok/s** | **+4.2%** |
| Japanese History (`temp=0.7`, production) | 79.24 tok/s (chunk2 83.7) | **85.78 tok/s** (chunk2 **96.2 tok/s**) | **+8.3%** |
| Python Code (`temp=0.0`) | 78.76 tok/s | 78.08 tok/s (chunk2 **85.3**) | parity |


### Stage 1+2: B-1 Kernel Fusion + Online Cost-Model Specter `K*` (2026-12-19)

Eliminates **152 WDDM launches & transfers per decode step** (`~60,000` per 512 tokens) with **zero extra VRAM** and **bit-identical math**, paired with an online throughput-maximizing Specter `K*` profiler:

- **Fused `nc_wide_write_read_rmsnorm` (`--fuse-ops 1`, default ON)**: Fuses `wide_write` + next-stage `wide_read_rmsnorm` across all 40 Attn->FFN transitions, 39 inter-block transitions, and the final readout (`-80` WDDM launches/step & `-80` `d_streams` round-trips).
- **Zero-Copy Mapped `h_latent_cpu` + `nc_add_rmsnorm_f32_to_bf16`**: Reads CPU cold-expert latent output (`<= 12 KB`) directly from pinned mapped host memory inside the RMSNorm kernel (`-36` H2D copies & `-36` `nc_add_f32` launches/step).
- **Online Cost-Model Specter `K*` (`--specter 1`) + `Vlen>=3` Admission Filter**: Maximizes `(1 + E[acc(K)]) / T_step(K)` using per-`Vlen` EMA timings, conditional per-position acceptance `p_cond[0..2]`, `1->2->3` warmup, 12-step round-robin probing, dynamic `--mtp-floor`, and committed/shared-expert priority admission.
- *(Note: Coarse 1-block HIP Graph `--coarse-graphs` was A/B tested and explicitly rejected due to Windows WDDM ROCm 10.2 `hipGraphLaunch` instability.)*

| Workload (`q6all` 95B, 512 tok, RX 7800 XT 16 GB) | Orig Baseline | Phase 1+2 (`FR48K+Async`) | **+ B-1 FuseOps + Specter `K*`** | Total Gain |
|---|---:|---:|---:|---:|
| Japanese History (`temp=0.0`, `floor=0.60`) | 42.57 tok/s | 49.81 tok/s | **53.42–54.08 tok/s** | **+25.5% to +27.0%** |
| Japanese History (`temp=0.7`, production) | 40.97 tok/s | 47.86 tok/s | **50.70–51.22 tok/s** | **+23.7% to +25.0%** |
| Python Code Refactoring (`temp=0.0`, `floor=0.50`) | 42.34 tok/s | 48.02 tok/s | **51.77 tok/s** (MTP **78.0%**) | **+22.3%** |
| `--bench --pp 512 --tg 256` Cold Rep 1 | 36.35 tok/s | 38.90 tok/s | **44.67 tok/s** | **+22.9%** |
| `--bench --pp 512 --tg 256` Warm Rep 2 / 3 | 45.71 / 46.32 | 44.36 / 43.13 | **48.25 / 48.37 tok/s** | **+5.6% / +4.4%** |


### Stage 4 + Phase 3: Apto Deque Work-Stealing + TurboQuant-4 KV & Quest DSA (2026-12-19)

- **Stage 4 — Conditional Apto Deque Self-Adaptive Work-Stealing (`--apto-steal 1 --apto-min-cold 10`)**: On decode verification windows (`T=3..4`) with heavy cold misses (`M >= 10`), sorts cold experts ascending by token multiplicity (1-token experts left -> 6-core AVX2 CPU; multi-token shared experts right -> double-buffered `g.slab` via PCIe 3.0 + RDNA3 `split_slab_add`), self-adapting the split ratio per layer via non-blocking `cudaEventQuery(ready)` feedback. **Zero extra VRAM, 100% lossless.**
- **Phase 3 — TurboQuant-4 KV (`--kv-quant tq4`) + Quest Non-Eviction Page-Pruned DSA Indexer (`--quest-pages 1`)**:
  - **TurboQuant-4 (ICLR 2026)**: 256-dim orthogonal Rademacher + warp FWHT rotation with 16-level Lloyd-Max optimal Gaussian codebook (`130 B` vs `512 B/tok` = **3.94x KV compression**) + pre-rotated `Q` (`k_rotate_q_tq4`) eliminating 32x redundant warp FWHTs.
  - **Quest Page-Pruned DSA Indexer (ICML 2024)**: Rollback-exact 64-token page Min/Max upper-bound pruning selecting Top-128 pages (`8,192` candidates, always keeping 16 recent pages) before exact Top-2048 selection at `> 8K` context.

| Workload (`q6all` 95B, RX 7800 XT 16 GB) | Before | **With Apto + TQ4 + Quest** | Gain / VRAM Saved |
|---|---:|---:|---:|
| Python Code Refactoring (`16K`, `512 tok`, `t=0.0`) | 51.77 tok/s | **54.63 tok/s** (orig 42.34: **+29.0%**) | **+5.5%**, 0 B VRAM |
| `--bench --pp 512 --tg 256` Cold Rep 1 / Warm Rep 3 | 44.67 / 48.37 | **45.33 / 51.60 tok/s** | **+1.5% / +6.7%** |
| Japanese `16K` (`256 tok`, `t=0.0`, BF16 vs TQ4) | 53.15 tok/s (84 slots) | **53.47 tok/s (85 slots)** | **+0.6%**, +1 slot |
| `64K` ctx (`12.9K` JA NIAH Needle + Code Recall) | 56.4 tok/s (77 slots) | **58.6 tok/s (81 slots)**, **100% NIAH PASS** | **+3.9%**, **-420 MiB (+4 slots)** |
| `128K` ctx (`--pp 16384 --tg 128`, BF16 vs TQ4+Quest) | 37.95 tok/s (65 slots, 49.6% hit) | **38.95 tok/s (77 slots, 53.5% hit)** | **+2.6%**, **-1.06 GiB (+12 slots/MoE!)** |



### Phase 4: QTIP 3.0bit Bitshift Trellis Hybrid (`VRAM=QTIP3 / RAM=MXFP4`) + Native Tekken v15 Tool Calling (2026-12-20)

- **QTIP 3.0bit Hybrid (`--expert-quant qtip3_vram_mxfp4_ram --qtip-sidecar ...QTIP3-L14.ncqtip`)**:
  - Offline RX 7800 XT 64 KiB LDS FP16 Bitshift Trellis Viterbi encoder (`L=14, K=3, V=1, T_seq=256`, `HYB_Q8` 256-entry exact Gaussian quantile LUT, one-sided `had128` + Block-Schur LDLQ `sigma_reg=1.50` + orthogonal Output Gain Correction) compresses all 29 MoE layers (14,848 experts) from `4.25 bpw` (`3.188 MiB/exp`) to `3.012 bpw` (`2.259 MiB/exp`, **-29.1%**).
  - **RDNA3 GPU (`nc_qtip_sm86.cuh`)**: 512 B LDS BF16 LUT + native `v_dot2_f32_bf16` + zero-LDS Wave32 `had128` runs **`T=4` MTP-3 verify 2.0× faster than MXFP4** (`316.2 µs` vs `629.6 µs`, `cos=0.999985`), including `slab_qtip` (`--stage-min 16 --cache-warm 64`) and `split_slab_add_qtip` (`--apto-steal 1`).
  - **Hybrid Pivot (`VRAM=QTIP3 / RAM=MXFP4`)**: Ryzen 5 5500 AVX2 `dot_q8_4r` already saturates DDR4-2666 at `38.25 GB/s` (`87.4 µs/exp`), whereas AVX2 QTIP3 is ALU-bound (`12.96×`). Keeping cold experts in native MXFP4 on RAM (`non-pinned`) while storing QTIP 3.0bit in VRAM expands VRAM resident slots by **+45.9%** (`85 -> 124/512`, `8.29 GiB` VRAM, `--vram-reserve-gb 3.0`, no `hipGraph`), lifts VRAM hit rate `+11.9 pt` (`63.1% -> 75.0%`), and keeps 29-layer held-out quality well inside gate (**`dPPL = +1.55%`**, **`KL = 0.00920`**, `97.1%` Top-1 agreement).
- **Native Tekken v15 OpenAI Tool Calling (`serve/nemochonk_server.py`)**:
  - Full `tools`, `tool_choice` (`auto`/`none`/named), `response_format.json_schema`, single & parallel `tool_calls`, `role="tool"` `[TOOL_RESULTS]` formatting, SSE streaming (`delta.tool_calls` + `finish_reason="tool_calls"`), and `meta.n_ctx` in `/v1/models` (8/8 unit tests + 10/10 live schema-exact tool calls, 0 JSON errors).
- **Verification**: `nc_unit_test.exe` **30/30 PASS** (29 existing + QTIP `had128`/AVX2/`.ncqtip` roundtrip).

| Workload (`q6all` 95B, RX 7800 XT 16 GB, `--vram-reserve-gb 3.0`) | MXFP4 Baseline (`85/512`) | **QTIP3 29L Hybrid (`124/512`)** | Gain / Quality |
|---|---:|---:|---|
| VRAM Resident Experts (`--draft-slots 256`) | `2,636 / 14,848` (`8.30 GiB`) | **`3,728 / 14,848` (`8.29 GiB`)** | **+45.9% slots/MoE**, 0 B extra VRAM |
| `--eval-ppl` (313 held-out JA+EN+Code tok, `T=1`) | `5.1787` (`21.78 tok/s`) | **`5.2592` (`24.66 tok/s`)** | **+13.2%**, `dPPL=+1.55%`, **`KL=0.00920`** |
| `--bench --pp 512` (warm Rep 2) | `131.43 tok/s` | **`157.63 tok/s`** | **+19.9%** |
| `--bench --tg 256` (warm Rep 2, VRAM hit / MTP acc) | `50.18 tok/s` (`63.1%` / `72.8%`) | **`53.79 tok/s` (`75.0%` / `75.5%`)** | **+7.2%** (`+11.9 pt` hit, `+2.7 pt` MTP) |
| HTTP E2E Tekken v15 Tool Calling (Turn 1 / Turn 2) | `41.38` / `45.66 tok/s` | **`50.88` / `51.53 tok/s`** | **+23.0% / +12.9%**, 10/10 JSON-exact |


### Phase 5–8A: RDNA3 Wave32 WMMA Prefill + Layer-First Macro Chunking (`1,010–1,107 tok/s` Prefill @ PCIe 3.0) + Zero-Hist GDP & `NT_M=8` (2026-12-21..22)

Breakthrough prefill and long-context decode acceleration for `strata-nemochonk` on a single **RX 7800 XT 16 GB (`gfx1101`) + Ryzen 5 5500 (PCIe 3.0 x16)** — raising real-world prefill **6.8×** (`~160 -> 1,012–1,107 tok/s`) with **zero extra VRAM** (`--vram-reserve-gb 3.0`, `128K` context, no `hipGraph`):

- **Phase 5 — Wave32 WMMA Grouped MoE + Layer-First Prefill + MTP `kv_only` + Fused GDP (`nc_hip_wmma_moe.cuh`, `nc_hip_gdp_fused.cuh`, `nc_hip_wmma_gemm.cuh`)**:
  - Native RDNA3 Wave32 INT8 WMMA (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) for MXFP4 & Dense `Q6_B32`, and on-the-fly Trellis decode → Wave32 BF16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`) for QTIP 3.0bit (`cos=0.999993`) with deterministic CSR scatter-add.
  - Layer-First Macro Chunking amortizes cold-expert PCIe 3.0 H2D across up to `16,384` tokens per layer using existing `g.slab[0..1]` (zero cross-layer slot borrowing), while `run_mtp_batch` uses `kv_only=true` early return during prefill (`-90%` MTP prefill overhead).
  - Wave32 Fused GDP `T=1..8` (`4 -> 1` kernel launch per GDP layer, bit-exact conv history) + AVX2 Eigen rational `tanh8` & 256-entry E8M0 LUT for CPU cold experts.
- **Phase 6 — `H_streams` Async Copy Overlap + Zero-Hist GDP Verify (`nc_gdp_prefill_hip.cuh`)**:
  - Overlaps `H_streams` PCIe transfers with compute and eliminates `106.5 MiB` of GDP verify history buffers (`+2` resident QTIP3 slots/layer).
- **Phase 7 — QTIP3 WMMA `NT_M=8` (`KT=128`) + True Double-Buffered Cold Slab Prefetch**:
  - Doubles QTIP3 WMMA token tile width to `128` pairs/CTA (`KT=128`) and hides cold-expert PCIe H2D behind compute across slabs.
- **Phase 8A — `macro_cap=16384` 1-Pass Long Prefill + QTIP3 Scratch Budget Fix + NaN/Inf Logit Guard**:
  - Raises Layer-First `macro_cap` to `16,384` (1-pass `pp10240 -> 1,046.7 tok/s`), fixes QTIP3 scratch accounting, and guards sampling logits against NaN/Inf.

| Live Production 128K Workload (RX 7800 XT 16 GB, PCIe 3.0, QTIP3 Hybrid) | Prompt / Cached | Fresh Prefill | Prefill Time | **Prefill Speed** | **Decode (`tg`)** |
|---|---:|---:|---:|---:|---:|
| Multi-turn Tool Agent (25K ctx) | 25,336 / 11,624 | 13,712 tok | 13.54 s | **1,012.9 tok/s** | **62.41 tok/s** |
| Multi-turn Tool Agent (41K ctx) | 41,189 / 25,852 | 15,337 tok | 13.86 s | **1,106.6 tok/s** | **57.80 tok/s** |
| Cold 57K Long Prompt (`cached=0`) | 57,044 / 0 | 57,044 tok | 52.95 s | **1,077.2 tok/s** | **51.83 tok/s** |
| Cold 63.5K Long Prompt (`cached=0`) | 63,545 / 0 | 63,545 tok | 58.25 s | **1,090.9 tok/s** | **52.09 tok/s** |
| Warm Prefix-Cached Turn (25.8K ctx) | 25,853 / 25,335 | 518 tok | 1.59 s | — | **69.77 tok/s** |


### Phase 9: QTIP v2 3-Tier Mixed Precision (`2.0/3.0bit`, `NCQTIP02`) + RDNA3 `u24` / `v_bfe_u32` Kernels (`57.55 tok/s` Warm / `55.55 tok/s` Cold) (2026-12-25)

Pushes **NemoChonk-Nano-95B-A7B-Heretic** solidly past **50+ tok/s** across cold, warm, code, and tool-calling workloads on a single **RX 7800 XT 16 GB (`gfx1101`) + Ryzen 5 5500 (6C/12T AVX2) + 96 GiB DDR4-2666** while keeping `--dense-quant q6all`, `--vram-reserve-gb 3.0`, `--quest-pages 0`, and zero `hipGraph`:

- **`.ncqtip` v2 (`NCQTIP02`) 3-Tier Mixed Precision (`23.97 GiB` total sidecar vs `32.76 GiB` QTIP3 / `46.22 GiB` MXFP4)**:
  - Protected sensitive layers (`blk.3, 4, 37, 40`): 100% `K=3` (`3.0bit`, `HYB_Q8`).
  - Other 25 MoE layers: **Tier-1 Top-32 prior** pinned in VRAM at `K=3 HYB_Q8` (protected from LRU eviction, and skipped from MXFP4 host RAM `-2.49 GiB`), **Tier-2 ranks 32..159** at `K=2` (`2.0bit`, `1.509 MiB/exp`) `HYB_Q8`, **Tier-3 ranks 160..511** at `K=2 HYB_Q4` (16-entry LUT).
  - Expands VRAM resident experts by **+49.1%** over QTIP3 (`110 -> 164/512` slots/MoE @ 8K ctx, `4,848/14,848` experts in `8.32 GiB` VRAM; `153/512` @ 70K ctx).
  - Preserves 100% backward compatibility with `NCQTIP01` (`--expert-quant qtip3_vram_mxfp4_ram`) for instant rollback.
- **Bit-Exact RDNA3 `gfx1101` Kernel Optimizations (`nc_qtip_sm86.cuh`, zero spills, `cos_hot=0.999995`)**:
  - **Full-rate `v_mad_u32_u24` hash split (`qtip_hash_top8_u24`)**: bit-exact modular split of `0x9E48F9B1` eliminating quarter-rate 32-bit `v_mul_lo_u32` (`hot_ms` **-37.0%**, zero re-encoding).
  - **Sliding-window `v_bfe_u32` trellis extraction + `uint2` + `__shfl_up_sync` + `s_lut` Q4 broadcast + `t.n==1` uniform fast path**: eliminates serial trellis shift chains and `q4_shift` from the inner loop (`-31%` ISA ops/weight, `hot_ms` further **-14.4%**).
- **Verification**: `nc_unit_test.exe` **40/40 PASS** (`QTIP v2 Mixed HIP Wave32 + WMMA: cos_hot=0.999995, cos_wmma=0.999995, max_abs=1.0056e-03`, `CPU AVX2 vpermps Q4 err=4.77e-06`).

| Workload (`q6all` 95B-Heretic, `--vram-reserve-gb 3.0`, `--quest-pages 0`) | QTIP3 Hybrid (`110/512`) | **QTIP v2 C1 (`164/512` @ 8K / `153/512` @ 70K)** | Gain / Quality Gate |
|---|---:|---:|---|
| VRAM Resident Experts (`--draft-slots 256`, 8K ctx) | `3,336 / 14,848` (`7.36 GiB`) | **`4,848 / 14,848` (`8.32 GiB`)** | **+49.1% trunk slots**, `free=3.01 GiB` |
| Sidecar Size / Host MXFP4 RAM | `32.76 GiB` / `46.22 GiB` | **`23.97 GiB` / `43.73 GiB`** | **-8.79 GiB sidecar / -2.49 GiB RAM** |
| `--bench --pp 512 --tg 256` Cold (Rep 1) | — | **`pp 293.00` / `tg 55.55 tok/s`** | Hit `74.2%`, MTP `2.35 tok/step` |
| `--bench --pp 512 --tg 256` Warm (Rep 2) | `pp 267.7` / `tg 39.59 tok/s` | **`pp 373.19` / `tg 57.55 tok/s`** | **PP +39.4% / TG +45.4%** (Hit `81.5%`) |
| Deterministic (`specter=0, apto=0, temp=0, 256T`) | `39.06 tok/s` (`62.0%` hit) | **`45.37 tok/s` (`86.3%` hit)** | **+16.2%** (`+24.3 pt` hit) |
| CODE 512T (`temp=0`, `specter=1, apto=1`) | `33.88 tok/s` (`79.8%` hit) | **`50.32 tok/s` (`85.1%` hit)** | **+48.5%**, `max_line_repeat=1` (0 loops) |
| Held-out 29L PPL & KL (313 JA+EN+Code tok vs MXFP4 `5.1818`) | `KL=0.01050` | **`PPL=5.2887 (+2.06%)`**, **`KL=0.03306`** | **PASS** (`dPPL <= +3.0%`, `top1=93.3%`) |
| HTTP JA 512T (`T=0.7`, 70K ctx) | — | **`45.87 tok/s`**, `loop=False` | **PASS** (0 repetition loops) |
| HTTP 10-Case Tekken v15 OpenAI Tool-Calling | `10/10` | **`10/10 PASS`**, `JSON err=0`, **`52.2 tok/s`** | **PASS** |
| HTTP 20K / 65K Long-Context NIAH (`--quest-pages 0`) | — | **`20K: PASS (49.19 tok/s)` / `65K: PASS (43.00 tok/s)`** | **100% Needle Recall** |

