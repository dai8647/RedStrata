# RedStrata Development History & Milestone Benchmarks (Phase 0 – Phase 9)

This archive preserves the step-by-step optimization progression of `strata-nemochonk` (`gfx1101` / RX 7800 XT 16 GB) from the initial HIP port (`20.34 tok/s`) through QTIP v2 (`57.55 tok/s`). For the latest unified production architecture (Phase 2/2B/3 paper implementations, LSA-16, IndexServe INT8 `K_index`, Qwen4 Unbound v2.0 + Vision, and Strata v0.2.47 ports), see the main [README.md](../README.md).

---

## Phase 0: Initial HIP Port & WDDM Discovery (`20.34 → 52.28 tok/s`)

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

### Dense Quantization Modes (`RESERVE=3.0`, `--draft-slots 256`, `--mtp-floor 0.60` for JA)

| `--dense-quant` | Dense VRAM | VRAM Slots / MoE | `--bench` Rep 2 (`pp` / `tg`, MTP acc) | Japanese 512 tok Cold (MTP acc) | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`q6all`** | `4.01 GiB` | `86 / 512` | `131.09` / `48.94 tok/s` (72.9%) | `49.77 tok/s` (**69.1%**) | **Highest precision (production default)** |
| **`q4mix`** (GDP/FFN Q4 + Head Q6) | `3.43 GiB` | `93 / 512` | `133.09` / **`52.28 tok/s`** (**76.0%**) | `48.77 tok/s` (54.5%) | Fastest English / Code + high acc |
| **`q4mix+`** (DSA/Latent Q4 + Head Q6) | `3.24 GiB` | `95 / 512` | `134.25` / `50.39 tok/s` (68.6%) | **`50.63 tok/s`** (64.0%) | Best JA speed/precision balance |
| **`q4all`** (GDP/FFN/Head Q4) | `3.25 GiB` | `95 / 512` | `134.33` / `50.47 tok/s` (65.0%) | **`51.65 tok/s`** (61.1%, 9.89s) | Fastest Japanese cold decode |
| `q4full` (All except Router/Indexer Q4) | `3.06 GiB` | `97 / 512` | **`134.88`** / `51.82 tok/s` (65.8%) | `51.27 tok/s` (54.1%) | Minimum Dense VRAM |

---

## Phase 1–2: JA-Protected FR-Spec + Zero-Bubble Async Route + B-1 Kernel Fusion + Specter `K*` (2026-12-19)

- **JA-Protected FR-Spec (`--draft-vocab 49152`)**: Packs a 49,152-row Q6 draft `lm_head` (`117 MiB`, 1 expert slot cost) protecting 100% of Japanese/CJK (`17,261`), partial UTF-8 (`2,340`), special/bytes (`1,256`), plus top-28,295 ASCII/Code tokens (`~46%` draft speedup, lossless target verification).
- **Zero-Bubble Async Route Pipeline (`--async-route 1`)**: Polls prior admissions first, records a timing-disabled `route_ev`, and immediately enqueues `split_hot + GDP/DSA mixer + shared_w1/w2` before dispatching CPU cold experts.
- **B-1 Kernel Fusion (`--fuse-ops 1`, default ON)** + **Zero-Copy Mapped `h_latent_cpu`**: Eliminates 152 WDDM launches & transfers per decode step (`-80` wide write/read RMSNorm round-trips, `-36` H2D copies & `-36` `nc_add_f32` launches/step).
- **Online Cost-Model Specter `K*` (`--specter 1`)**: Maximizes `(1 + E[acc(K)]) / T_step(K)` using per-`Vlen` EMA timings and conditional per-position acceptance. *(Coarse 1-block HIP Graph `--coarse-graphs` was A/B tested and rejected due to Windows WDDM ROCm 10.2 `hipGraphLaunch` instability.)*

| Workload (`q6all` 95B, 512 tok, RX 7800 XT 16 GB) | Orig Baseline | Phase 1+2 (`FR48K+Async`) | **+ B-1 FuseOps + Specter `K*`** | Total Gain |
|---|---:|---:|---:|---:|
| Japanese History (`temp=0.0`, `floor=0.60`) | 42.57 tok/s | 49.81 tok/s | **53.42–54.08 tok/s** | **+25.5% to +27.0%** |
| Japanese History (`temp=0.7`, production) | 40.97 tok/s | 47.86 tok/s | **50.70–51.22 tok/s** | **+23.7% to +25.0%** |
| Python Code Refactoring (`temp=0.0`, `floor=0.50`) | 42.34 tok/s | 48.02 tok/s | **51.77 tok/s** (MTP **78.0%**) | **+22.3%** |
| `--bench --pp 512 --tg 256` Cold Rep 1 / Warm Rep 3 | 36.35 / 46.32 | 38.90 / 43.13 | **44.67 / 48.37 tok/s** | **+22.9% / +4.4%** |

---

## Stage 4 & Phase 3 (Legacy): Apto Deque Work-Stealing + TurboQuant-4 KV + Quest DSA (2026-12-19)

- **Apto Deque Self-Adaptive Work-Stealing (`--apto-steal 1`)**: Sorts cold experts ascending by token multiplicity (1-token experts → 6-core AVX2 CPU; multi-token shared experts → double-buffered `g.slab` via PCIe 3.0 + RDNA3 `split_slab_add`), self-adapting per layer via `cudaEventQuery`.
- **TurboQuant-4 KV (`--kv-quant tq4`)**: 256-dim orthogonal Rademacher + warp FWHT rotation with 16-level Lloyd-Max codebook (`130 B` vs `512 B/tok` = **3.94× KV compression**) + pre-rotated `Q` (`k_rotate_q_tq4`).

| Workload (`q6all` 95B, RX 7800 XT 16 GB) | Before | **With Apto + TQ4** | Gain / VRAM Saved |
|---|---:|---:|---|
| Python Code Refactoring (`16K`, `512 tok`, `t=0.0`) | 51.77 tok/s | **54.63 tok/s** | **+5.5%**, 0 B VRAM |
| `64K` ctx (`12.9K` JA NIAH Needle + Code Recall) | 56.4 tok/s (77 slots) | **58.6 tok/s (81 slots)**, **100% NIAH PASS** | **+3.9%**, **-420 MiB (+4 slots)** |
| `128K` ctx (`--pp 16384 --tg 128`, BF16 vs TQ4) | 37.95 tok/s (65 slots) | **38.95 tok/s (77 slots)** | **+2.6%**, **-1.06 GiB (+12 slots/MoE)** |

---

## Phase 4: QTIP 3.0bit Trellis Hybrid (`VRAM=QTIP3 / RAM=MXFP4`) + Native Tekken v15 Tool Calling (2026-12-20)

- Offline RX 7800 XT 64 KiB LDS FP16 Bitshift Trellis Viterbi encoder (`L=14, K=3, V=1`, `HYB_Q8`, one-sided `had128` + Block-Schur LDLQ) compressed 29 MoE layers from `4.25 bpw` to `3.012 bpw` (**-29.1%**), raising VRAM resident slots from `85 → 124/512` (`dPPL=+1.55%`, `KL=0.00920`, `97.1%` Top-1 agreement).
- Added full native Tekken v15 OpenAI Tool Calling (`tools`, `tool_choice`, `response_format.json_schema`, SSE `delta.tool_calls`) in `serve/nemochonk_server.py`.

---

## Phase 5–8A: RDNA3 Wave32 WMMA Prefill + Layer-First Macro Chunking (`1,010–1,107 tok/s` Prefill @ PCIe 3.0) (2026-12-21..22)

- Native RDNA3 Wave32 INT8 WMMA (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) for MXFP4 & Dense `Q6_B32`, and on-the-fly Trellis decode → Wave32 BF16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`) for QTIP (`cos=0.999993`).
- Layer-First Macro Chunking (`macro_cap=16384`) amortizes cold-expert PCIe 3.0 H2D across up to 16K tokens/layer (`~160 → 1,012–1,107 tok/s` prefill, **6.8× speedup**).
- Wave32 Fused GDP `T=1..8`, `H_streams` async copy overlap, Zero-Hist GDP verify (`-106.5 MiB`), QTIP WMMA `NT_M=8` (`KT=128`), and NaN/Inf logit guard.

| Live Production 128K Workload (RX 7800 XT 16 GB, PCIe 3.0, QTIP3 Hybrid) | Prompt / Cached | Fresh Prefill | Prefill Time | **Prefill Speed** | **Decode (`tg`)** |
|---|---:|---:|---:|---:|---:|
| Multi-turn Tool Agent (25K ctx) | 25,336 / 11,624 | 13,712 tok | 13.54 s | **1,012.9 tok/s** | **62.41 tok/s** |
| Multi-turn Tool Agent (41K ctx) | 41,189 / 25,852 | 15,337 tok | 13.86 s | **1,106.6 tok/s** | **57.80 tok/s** |
| Cold 63.5K Long Prompt (`cached=0`) | 63,545 / 0 | 63,545 tok | 58.25 s | **1,090.9 tok/s** | **52.09 tok/s** |
| Warm Prefix-Cached Turn (25.8K ctx) | 25,853 / 25,335 | 518 tok | 1.59 s | — | **69.77 tok/s** |

---

## Phase 9: QTIP v2 3-Tier Mixed Precision (`2.0/3.0bit`, `NCQTIP02`) + RDNA3 `u24` / `v_bfe_u32` Kernels (`57.55 tok/s`) (2026-12-25)

- **`.ncqtip` v2 (`NCQTIP02`, `23.97 GiB` vs `32.76 GiB` QTIP3 / `46.22 GiB` MXFP4)**: Protected layers (`blk.3, 4, 37, 40`) at `K=3 HYB_Q8`; other 25 MoE layers split into Tier-1 Top-32 prior (`K=3 HYB_Q8`, pinned & skipped from host MXFP4 RAM `-2.49 GiB`), Tier-2 ranks 32..159 (`K=2 HYB_Q8`), Tier-3 ranks 160..511 (`K=2 HYB_Q4`). Expands VRAM resident experts `+49.1%` (`110 → 164/512` @ 8K ctx, `153/512` @ 70K ctx, `dPPL=+2.06%`, `KL=0.03306`).
- **Bit-exact RDNA3 `v_mad_u32_u24` hash split + sliding-window `v_bfe_u32` trellis extraction**: `hot_ms` `-37.0%` + `-14.4%`, `cos_hot=0.999995`, zero register spills.
- **Peak Phase 9 `--bench --pp 512 --tg 256`**: Cold Rep 1 `pp 293.00 / tg 55.55 tok/s`; Warm Rep 2 `pp 373.19 / tg 57.55 tok/s` (Hit `81.5%`).
