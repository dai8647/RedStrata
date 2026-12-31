# RedStrata

**AMD Radeon RDNA3 (`gfx1101` / RX 7800 XT 16 GB) Specialized Fork & HIP Port of [Strata](https://github.com/Niko1221/Strata)**

> **Mistral 5 NemoChonk-Nano-95B-A7B (`CHiPS-QTIPv2-Hybrid`) at `54–66.5 tok/s` decode / `1,188–1,211 tok/s` prefill (65K NIAH PASS)**, **Qwen4-35B-A3B (`Unbound v2.0` on Strata `v0.2.47` + CPU Vision) at `91–139.6 tok/s` decode / `2,343 tok/s` prefill**, and **Swift-Qwen3.8-Flash-Next (`IQ3_S`, 83.6 GB on Strata `v0.2.47`) at `44.2–61.0 tok/s` decode / `745 tok/s` prefill** — all running locally on a single **16 GB AMD RX 7800 XT (`gfx1101`) + Ryzen 5 5500 (6C AVX2) + 96 GiB DDR4-2666 RAM (PCIe 3.0 x16)**.

---

## Highlights / 主な特徴

- **Full AMD HIP (`gfx1101`, Wave32) Engine for 95B Sparse-MoE (`strata-nemochonk`)**:
  - RDNA3 native `v_dot2_f32_bf16`, `v_mad_u32_u24`, `v_bfe_u32`, Wave32 INT8/BF16 WMMA grouped MoE, Layer-First macro prefill (`1,188+ tok/s` over PCIe 3.0), QTIP v2 3-tier mixed precision (`156/512` VRAM slots/MoE = `30.5%`), TurboQuant-4 KV (`3.94×` compression), and Windows WDDM doorbell/non-paging tuning.
- **Paper-Driven Phase 2 / 2B / 3 Optimizations (All CLI-Gated & A/B Verified)**:
  - **Production Unified Preset** (`--psr-mode exact --eat-enable --cusum-internal-guard --lsa-enable --idx-k-quant int8 --min-experts-vram-gib 7.5`) achieves **61.50 tok/s** (2K), **52.96 tok/s** (16K), **56.03 tok/s** (65K), **32K/65K NIAH PASS**, and **0 source compiler warnings**.
  - **Internal-State CUSUM + GDN-Safe EAT (`T=2` probe)** ported across **all three model families** (`NemoChonk-95B`, `Qwen4-35B-A3B`, and `Flash-Next-83GB`).
- **RX 7800 XT `gfx1101` Tuning & Upstream Strata `v0.2.47` Ports (`q4_lite` / `flash_next`)**:
  - Includes the calibrated **[`tuning/gfx1101-hipblaslt-100500.txt`](tuning/gfx1101-hipblaslt-100500.txt)** table (`0` prefill fallbacks, up to `7.59×` GEMM speedup) requested in Issue #1, plus upstream `v0.2.47` ports (rocBLAS `<exe>/tuning/` auto-discovery, `STRATA_RDNA23_EXACT` prefill-share guard, 2-stage `15/16 → 3/4` OOM cache backoff, Wave64 `ballot_sync` safety).
- **VRAM Cache-Biased MoE Router (`--cache-bias` / `NCX_CACHE_BIAS`, Strata PR #11523 Port) & Windows Clang AVX2 Fix (PR #12660)**:
  - Opt-in zero-VRAM 64-byte register bitmask tie-breaking during decode (`T <= 8`) while preserving exact sigmoid routing weights (`0.0` default = 100% lossless). On RX 7800 XT 16 GB (`156/512` VRAM slots = `30.5%`), **`--cache-bias 0.05`** lifts `--bench` decode **`+58.3%` at 2K (`36.32 → 57.51 tok/s`, VRAM Hit `77.5% → 89.1%`)** and **`+70.6%` at 512 (`24.77 → 42.25 tok/s`)** while keeping MTP acceptance intact.
  - Also ports upstream Strata PR #12660 (`__clang__` `no_fuse` barrier in `engine/src/quant/x86/` for Windows Clang AVX2 builds).
- **Verified Modular Architecture & Unit Test Suite**:
  - `nc_unit_test.exe`: **53 PASS / 1 SKIP** (single-GPU skip on multi-GPU P2P test; includes `--cache-bias` router verification), **0 source compiler warnings**.
  - `reasoning_guards_test.exe` (`q4_lite` & `flash_next`): **ALL PASS**.

---

## Testbed Hardware & Software / 検証環境

| Component | Spec |
| :--- | :--- |
| **GPU** | AMD Radeon RX 7800 XT 16 GB (`gfx1101`, RDNA3, 60 CU, Wave32, 624 GB/s) |
| **CPU** | AMD Ryzen 5 5500 (6C / 12T Zen 3, AVX2 + FMA) |
| **RAM** | 96 GiB DDR4-2666 Dual-Channel (~30 GB/s) |
| **Motherboard / PCIe** | ASUS TUF GAMING A520M-PLUS (**PCIe 3.0 x16**, ~12 GB/s) |
| **OS & Toolchain** | Windows 11, TheRock ROCm (`device-gfx1101`, Clang), MSVC `14.44`, CMake + Ninja |

---

## Latest Production Benchmarks / 最新ベンチマーク結果

### 1. Mistral 5 NemoChonk-Nano-95B-A7B (`CHiPS-QTIPv2-Hybrid`, Unified Production Preset)

Unified flags: `--psr-mode exact --eat-enable --cusum-internal-guard --lsa-enable --idx-k-quant int8 --min-experts-vram-gib 7.5` (`--kv-quant tq4`, `--dense-quant q6all`, `--vram-reserve-gb 3.0`, Pattern A sampling `temp=0.6, top_p=0.95, top_k=0, min_p=0.05`).
VRAM layout at `131,072` max context: **Dense `4.35 GiB` + KV/Scratch `0.25 GiB` (`idx_k=164.4 MiB`, `-123.6 MiB` saved by INT8) + Experts `7.98 GiB` (`156/512` slots/MoE = `30.5%`)**.

#### `--bench` & Long-Context NIAH Gate (`refactor/nemochonk-modular` / merged `56ed367`)

| Context / Workload | Prefill (`pp`) | Decode (`tg`) | VRAM Hit | MTP Acc (`tok/step`) | Result |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **`--bench` 2K (`pp 2048 / tg 128`)** | `704.31 tok/s` | **`61.50 tok/s`** | `77.5%` | `65.2%` (`2.34`) | **PASS** |
| **`--bench` 16K (`pp 16384 / tg 128`)** | **`1,211.67 tok/s`** | **`52.96 tok/s`** | `75.9%` | `55.5%` (`1.91`) | **PASS** |
| **`--bench` 65K (`pp 65536 / tg 128`)** | **`1,188.82 tok/s`** | **`56.03 tok/s`** | `78.0%` | `62.9%` (`1.90`) | **PASS** |
| **32K NIAH (`REDSTRATA-ORBIT-78419`)** | `1,186.3 tok/s` | **`60.45 tok/s`** | — | — | **EXACT PASS** |
| **65K NIAH (`KESTREL-DELTA-90342`)** | `1,190.6 tok/s` | **`54.22–80.42 tok/s`** | — | — | **EXACT PASS** |

#### 3-Run ABBA Gate (`Base` vs `Daily` vs `Daily+EVICT`, Medians)

| Metric (3-run median) | Base (No New Flags) | **Daily (`--psr-mode exact --eat-enable --cusum-internal-guard`)** | Daily + EVICT (`min_guard=0.40`) |
| :--- | ---: | ---: | ---: |
| Bench 2K Decode / VRAM Hit | `58.65 tok/s` / `76.5%` | **`60.84 tok/s`** (`+3.7%`) / `75.9%` | `57.64 tok/s` / `75.2%` |
| Bench 16K Decode / VRAM Hit | `53.17 tok/s` / `74.4%` | **`54.08 tok/s`** (`+1.7%`) / **`76.7%`** | `54.56 tok/s` / `73.0%` |
| Serve 16K Decode / TPOT p50 | `51.19 tok/s` / `25.67 ms` | **`52.78 tok/s`** (`+3.1%`) / **`23.88 ms`** | `51.09 tok/s` / `23.68 ms` |

#### `--cache-bias` (Strata PR #11523) 4-Arm A/B Sweep (`--bench --pp 512,2048 --tg 128`, RX 7800 XT 16 GB)

Because a 16 GB GPU holds `156/512` experts (`30.5%`) in VRAM, adding a tiny routing tie-break bias (`--cache-bias` or `NCX_CACHE_BIAS`, decode `T <= 8` only; exact sigmoid weights preserved) shifts borderline experts onto VRAM without spending any extra VRAM (`64 B` register bitmask):

| Arm | Config | `pp 512` | `tg 128` @512 | VRAM Hit @512 | `pp 2048` | `tg 128` @2048 | VRAM Hit @2048 | MTP Acc @2048 | Apto Cold Experts @2048 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| A | Prod `f747156` (Baseline) | `302.89` | `24.77 tok/s` | `76.9%` | `833.20` | `36.32 tok/s` | `77.5%` | `64.9%` (`2.26`) | `585L / 2984` |
| B | `--cache-bias 0.00` (Default / Lossless) | `295.43` | `31.11 tok/s` | `76.8%` | `834.62` | `35.91 tok/s` | `72.4%` | `79.3%` (`2.15`) | `564L / 2993` |
| C | `--cache-bias 0.02` (Conservative) | `306.75` | `36.31 tok/s` | `83.4%` | `828.71` | `42.38 tok/s` (`+16.7%`) | `78.8%` | `76.8%` (`2.33`) | `533L / 2375` |
| D | **`--cache-bias 0.05` (16 GB Recommended)** | **`312.63`** | **`42.25 tok/s`** (`+70.6%`) | **`87.4%`** | **`839.15`** | **`57.51 tok/s`** (`+58.3%`) | **`89.1%`** | `68.8%` (`2.42`) | **`270L / 911`** (`-69.5%`) |

- **Recommended values / 推奨設定の目安**:
  - `0.0` (default): 100% bit-exact lossless routing.
  - `0.02`: Conservative speed boost (`+16.7%..+46.6%`) with minimal routing perturbation.
  - `0.05`: Sweet spot for 16 GB VRAM split-offload rigs (`+58.3%..+70.6%` decode, `-69.5%` cold-expert Apto pressure, MTP acceptance preserved).
- **Live HTTP `--serve` Quality Gate (`--cache-bias 0.05`, Pattern A `reasoning=high, temp=0.6, top_p=0.95, min_p=0.05`)**:
  - Verified on Japanese RDNA3/HIP explanation + `vec_add` / `float4` kernel coding + strict JSON arithmetic (`58.3%` exact): **`59.72–66.47 tok/s`** warm decode (`40.32 tok/s` cold Turn 1), **0 Hangul / 0 `¥n` / 0 NaN / 0 Inf**, clean EAT exit (`147–316` think tok).

#### Long-Horizon Agentic E2E Stress Test (58 Turns, up to 52K Context, Single-File Japanese Web App)

| Metric | Result (`f747156` + Pattern A + Unified Preset) |
| :--- | :--- |
| Session length / Peak context | **58 turns**, **`52,188` prompt tokens**, **`45,283` completion tokens** |
| Decode median (all turns / `30K+` ctx turns) | **`54.03 tok/s`** (max `71.85 tok/s`) / **`53.22 tok/s`** (36 turns `>= 30K`) |
| Single 12.2K-token HTML burst | **`62.65 tok/s`** (`12,208` tok), **0 `pageerror`**, **0 `console.error`**, **0 text glitches** |
| Prefix cache hit rate (warm median) | **`98.2%`** (max `99.9%`) |
| HTTP disconnects / MTP=0 drops / Gateway false aborts | **`0` / `0` / `0`** |
| EAT / Internal CUSUM triggers | `9` EAT triggers (min `175` think tok) / `3` Internal CUSUM triggers |

*(For the full Phase 0 → Phase 9 progression from `20.34 tok/s` to `57.55 tok/s`, see [docs/HISTORY.md](docs/HISTORY.md).)*

---

### 2. Qwen4-35B-A3B (`q4_lite` — Strata `v0.2.47` + Unbound v2.0 + CPU Vision + Reasoning Guards)

Full RX 7800 XT A/B report: [docs/FORK_BENCH_REPORT_QWEN4.md](docs/FORK_BENCH_REPORT_QWEN4.md) | Upstream `v0.2.47` (`03bfd7fa6`) + PR `#12660` + Reasoning Guards patch: [patches/strata-v0247-gfx1101-reasoning-guards.patch](patches/strata-v0247-gfx1101-reasoning-guards.patch)

- **Strata `v0.2.47` (`03bfd7fa6`) + Reasoning Guards Live HTTP `--serve` (RX 7800 XT 16 GB, `Unbound v2.0 Q4_K_M-Paired`, `STRATA_HC_Q8=0`, `--adapt-async 1`, `--cusum-internal-guard --eat-enable`)**:
  - **Startup**: `33.1 s` (`1,264 MiB` free VRAM, `hipBLASLt 100500` enabled).
  - **Long Prefill (`5,753 tok`)**: **`2,343.1 tok/s`** (`2,455 ms`, up from `1,912.5 tok/s` on `v0.2.29`, **`+22.5%`**).
  - **Decode**: **`91.4 tok/s`** cold Turn 1 → **`108.7 tok/s`** pass-2 (VRAM Hit `94.1%`); **`102.5 tok/s`** cold @5.7K ctx → **`139.6 tok/s`** pass-2 (VRAM Hit **`97.2%`**); **`101.0 tok/s`** warm Turn 3 @6.0K ctx (`5,972` reused).
  - **Quality Gate**: **0 Hangul / 0 `¥n` / 0 NaN / 0 Inf** across all turns.
- **CPU Vision (`strata-vision-hip.exe` + `mmproj-BF16.gguf`, `"gpu": false`)**: `0 MiB` VRAM overhead (preserves 100% of MoE expert slots), **1.75–2.48 s** E2E vision response.
- **Reasoning Guards A/B (`--cusum-internal-guard --eat-enable`, `qwen4_flashnext_guards_postfix.json`)**:
  - Loop prompt (`loop_cusum`): OFF hit `1,024` token ceiling with no `</think>` (`0` answer tokens); **ON tripped Internal CUSUM at `519` think tokens** (or EAT at `140` tokens) and cleanly closed `</think>`.
  - Sampled Japanese coding (`sampled_code`): OFF spent `1,014` think tokens (`9` answer tokens); **ON triggered EAT at `339` think tokens (`-66.6%` thinking)** and generated a full `684`-token answer at **`92.96 tok/s`** (`+9.5%` vs `84.91 tok/s` OFF).

---

### 3. Swift-Qwen3.8-Flash-Next (`IQ3_S`, 83.55 GB GGUF — Strata `v0.2.47` + Reasoning Guards)

Upstream `v0.2.47` (`03bfd7fa6`) + PR `#12660` + Reasoning Guards patch: [patches/strata-v0247-gfx1101-reasoning-guards.patch](patches/strata-v0247-gfx1101-reasoning-guards.patch)

- **Windows 11 Live HTTP `--serve` (`strata-flashnext.exe` / `strata.exe`, 16 GB VRAM + 41.61 GiB pinned RAM, 65K ctx, `--kv k8v4`, `--pcie-frac 0.35`, `--vram-reserve-mib 1536`, `--adapt-async 1`, `STRATA_HC_Q8=0`)**:
  - **Long Prefill (`6,012 tok`)**: **`745.2–754.3 tok/s`** (`7,971–8,068 ms`, **`+31.5%..+33.1%`** vs `v0.2.29` `566.6 tok/s`).
  - **Decode**: **`44.2–45.4 tok/s`** cold (`+11.3%` vs `v0.2.29` `39.7 tok/s`), **`48.0 tok/s`** pass-2 (VRAM Hit **`91.4%`**), **`61.0 tok/s`** warm Turn 3 @6.4K ctx (`6,395` reused, VRAM Hit `90.5%`, MTP `22/26`).
  - **Startup & Stability**: `62.4–63.1 s` load (`1,600–1,604 MiB` free VRAM, `hipBLASLt 100500` enabled, `0` disk spill), **0 Hangul / 0 `¥n` / 0 NaN / 0 Inf**.
  - **With `--cusum-internal-guard --eat-enable`**: math/code thinking trimmed `-10%` to `-33%` (`218 → 146/196` tok, `205 → 160` tok) with `0` speed loss.

---

## Paper-Based Implementations & A/B Verdicts / 論文ベース実装一覧

All Phase 2 / 2B / 3 optimizations are **CLI-flagged**, unit-tested, and A/B evaluated on RX 7800 XT 16 GB before deciding production default status:

| Method & Reference | Engine(s) | CLI Flag(s) | Production Status | Key Findings / A/B Verdict |
| :--- | :---: | :--- | :---: | :--- |
| **TurboQuant-4 KV** *(ICLR 2026)* | NemoChonk | `--kv-quant tq4` | **ON (Default)** | 256-dim Rademacher+FWHT + 16-level Lloyd-Max (`3.94×` KV compression, `+12` slots/MoE @ 128K). |
| **QTIP v2 Trellis Hybrid** *(arXiv:2406.11235 ext.)* | NemoChonk | `--expert-quant qtip2_vram_mxfp4_ram` | **ON (Hybrid)** | 3-tier `2.0/3.0bit` VRAM + native MXFP4 AVX2 RAM (`156–164/512` VRAM slots, `dPPL +2.06%`). |
| **FR-Spec JA-48K** *(arXiv:2502.14856)* | NemoChonk, Qwen4 | `--draft-vocab 49152` / `--mtp-draft-vocab` | **ON** | Protects 100% JA/CJK tokens; fits RX 7800 XT 64 MiB L3 (`-46%` draft cost, lossless verify). |
| **Specter Cost-Model `K*`** | NemoChonk | `--specter 1` | **ON** | Online `(1 + E[acc(K)]) / T_step(K)` dynamic draft length + admission filter. |
| **Apto Deque Work-Stealing** | NemoChonk | `--apto-steal 1 --apto-min-cold 5` | **ON** | Self-adaptive CPU/GPU cold-expert deque stealing (`0 B` VRAM, 100% lossless). |
| **PSR (Prefetch-Steered Routing)** *(arXiv:2610.34721)* | NemoChonk | `--psr-mode exact` *(opt-in: `steered`)* | **ON (`exact`)** | Decouples logical cache table from physical H2D, caps in-flight H2D `<= 2` (`+1.7%..+3.7%` ABBA median). |
| **EAT (Entropy-Driven Early Exit)** *(arXiv:2509.26522)* | **All 3** | `--eat-enable` `--eat-min-think-tokens` `--eat-var-thresh` | **ON** | Virtual `</think>` 1-token Shannon entropy `H_t` EMA variance at `\n\n` (GDN-safe `T=2` probe on Qwen4/Flash-Next). Cuts overthinking `13–66%` (`768 → 138` think tok on NemoChonk chat probe). |
| **Internal-State CUSUM Loop Guard** *(LoopBench, arXiv:2601.05693)* | **All 3** | `--cusum-internal-guard` `--cusum-thresh` | **ON** | Monitors hidden-state cosine spike + entropy collapse inside `</think>` loop; breaks lock-in cleanly (`think_tok=59` on NemoChonk, `519` on Qwen4). |
| **LSA-16 (LongCat Sparse Attention)** *(arXiv:2608.01662)* | NemoChonk | `--lsa-enable` `--lsa-sink-tokens 128` `--lsa-swa-tokens 512` `--lsa-cli-depth 1` | **ON** | 16-token page envelope (`LSA_PAGE=16`) + fixed sink/SWA + Cross-Layer Indexing (`32K/65K NIAH PASS`, `56.0 tok/s` @ 65K). |
| **IndexServe INT8 `K_index` + VRAM Guard** *(arXiv:2611.41127)* | NemoChonk | `--idx-k-quant int8` `--min-experts-vram-gib 7.5` `--idx-k-host-offload` | **ON** | Quantizes DSA `K_index` to INT8 (`164.4 MiB`, saves `123.6 MiB` @ 128K) and asserts experts keep `>= 7.5 GiB` VRAM. |
| **SP-MoE + HybriMoE LPT** *(arXiv:2510.10302 / 2504.05897)* | NemoChonk | Enabled in `split_hot` / LPT scheduler | **ON (Lossless)** | Priority-launches VRAM-resident WMMA GEMM on stream 0 while overlapping DMA + AVX2 CPU (small-batch cold experts). |
| **VRAM Cache-Biased MoE Router** *(Strata PR #11523)* | NemoChonk | `--cache-bias <f>` / `NCX_CACHE_BIAS` | **Opt-in (`0.0` default; `0.02–0.05` for 16 GB)** | Zero-VRAM 64B register bitmask tie-break (`T <= 8`) keeping exact sigmoid weights; `+58.3%` `pp2048/tg128` (`36.32 → 57.51 tok/s`, VRAM Hit `89.1%`) at `0.05`. |
| **EVICT Adaptive Verify `k*`** *(arXiv:2605.00342)* | NemoChonk | `--evict-adaptive-k` `--evict-profile-steps 32` | **Opt-in (OFF)** | Implemented & unit-tested; in 3-run ABBA, existing `Specter` outperformed EVICT on 2K (`60.84` vs `57.64 tok/s`), so kept opt-in. |
| **MoE-SpAc Window Sensor** *(arXiv:2603.09983)* | NemoChonk | `--moe-spac` | **Opt-in (OFF)** | Promotes multi-hit window experts via `victim_spac()` + `poll()`; kept opt-in for specialized workloads. |
| **CECAR ML Eviction & Pruning** *(arXiv:2611.20119)* | NemoChonk | `--cecar-evict` `--cecar-prune-thresh <f>` | **Opt-in (OFF)** | Feature-scored eviction + optional low-weight cold pruning (`0.0` default = lossless). |
| **MTI Sparse Entropy CFG** *(arXiv:2510.13940)* | NemoChonk | `--mti-enable` `--mti-gamma` `--mti-max-fire-rate 0.08` | **Opt-in (OFF)** | Sparse entropy-triggered weak-branch CFG with automatic fire-rate throttle. |
| **PRQuant Input Gather Runtime** *(arXiv:2609.22106)* | NemoChonk | `--prquant-manifest <path>` | **Opt-in (Ready)** | Extends input activation `C → C+k` via manifest for single MXFP4 GEMM (verified `<= 7.6e-6` err in `nc_unit_test`). |

---

## Linux / Official Strata Reproducibility & `gfx1101` Tuning (Issue #1)

Thanks to **[@GradyCheung](https://github.com/GradyCheung)** ([Issue #1](https://github.com/dai8647/RedStrata/issues/1)) for independently verifying RX 7800 XT (`gfx1101`) performance on **Linux (CachyOS, ROCm 10.2.0)** and diagnosing the Linux TTM stall issue:

### 1. Published `gfx1101` hipBLASLt Tuning Table
- **[`tuning/gfx1101-hipblaslt-100500.txt`](tuning/gfx1101-hipblaslt-100500.txt)** is now included in this repository (all 28 prefill GEMM shapes tuned for RX 7800 XT, `0` fallbacks).
- Drop it into `<engine_dir>/tuning/gfx1101-hipblaslt-100500.txt` (auto-discovered by `own_tuning_dir()`) or point `STRATA_HIPBLASLT_TUNING` to its path.
- With the upstream Strata `v0.2.47` (`3b438cee`) port included in RedStrata, `<engine_dir>/tuning/<arch>-rocblas-*.txt` is also auto-discovered with zero environment variables.

### 2. Reproducing `~40–41 tok/s` `IQ3_S` on Linux Official Strata (TTM Stall Fix)
On Linux ROCm/TTM, the default `--conversation-cache-mib` can park 227–293 MiB snapshots per round (~1% hit rate on single-turn/varied prompts), triggering TTM memory migration stalls (`12` stalls / `37 s` → `0–3` stalls / `0–2 s` when disabled, raising decode from **`34.25 → 40.05 tok/s` median** at 128K context):

```bash
strata \
  --short-read 64 \
  --pool-workers 5 \
  --host-core last \
  --vram-reserve-mib 1152 \
  --kv int8 \
  --kv-resident 20480 \
  --max-context 131072 \
  --conversation-cache-mib 0
```

> **Why Windows `q4_lite` reaches `84–116 tok/s` vs official Linux `~53 tok/s`**: In addition to `tuning/gfx1101-hipblaslt-100500.txt`, RedStrata's `q4_lite` fork enables `Rdna23Card::Rx7800Xt` (`STRATA_RDNA23=1`), Wave32 DPP/MMVQ kernels, L3-resident JA-48K `--mtp-draft-vocab` (`54 MiB` fits inside the RX 7800 XT 64 MiB Infinity Cache), and `--spec 5` built-in MTP head (`mtp-rt-iq4nl`).

---

## Key AMD RDNA3 / Windows WDDM Engineering Findings / 主な技術的知見

1. **Windows WDDM HIP Doorbell Kick (`+39.4%`)**: Calling `(void)hipStreamQuery(stream)` immediately after launching `split_hot` and `copy_stream` flushes WDDM user-mode command queues and restores GPU/CPU overlap.
2. **Windows WDDM Silent VRAM Paging Cliff (`+23–34%`)**: On a 16 GB RX 7800 XT under Windows 11, keeping `--vram-reserve-gb 3.0` (`strata-nemochonk`) or `--vram-reserve-mib 1216` (`q4_lite`) avoids silent WDDM system-RAM demotion (`split_hot` bandwidth `~36 GB/s → ~250 GB/s`).
3. **RDNA3 Native `v_dot2_f32_bf16` + `v_mad_u32_u24` + `v_bfe_u32`**: Replaces 50 emulated scalar ops per 8 MXFP4 weights with an 8-instruction 1 KiB LDS `bf16x2` LUT loop, and splits QTIP trellis hashing into full-rate 24-bit MADs (`hot_ms` `-37.0%`, `cos=0.999995`).
4. **GDN-Safe `T=2` EAT Probe & `\n\n` Window Truncation**: On hybrid Gated DeltaNet (`GDN`) models (`Qwen4`, `Flash-Next`), probing `</think>` must never mutate recurrent GDN state; RedStrata truncates multi-token speculative windows cleanly at `\n\n` and runs a side-effect-free `T=2` probe.
5. **Tekken v15 Space+Symbol Pretokenization**: Fixed whitespace+punctuation merging so Japanese prose and Markdown/code symbols match Mistral's reference tokenizer (`1/1/1` roundtrip in `nc_unit_test`).

---

## Quick Start: Build & Verify / ビルドと検証

### Prerequisites
- Windows 10/11 + AMD Adrenalin driver supporting ROCm (`gfx1101` / RDNA3) *(Linux ROCm builds use standard CMake + Ninja)*
- Visual Studio 2022 Build Tools (`MSVC 14.44+`), CMake, Ninja
- TheRock ROCm SDK (`rocm[libraries,devel,device-gfx1101]`)

### 1. Build `strata-nemochonk` (`gfx1101`)
```powershell
$env:ROCM_SDK = "C:\path\to\_rocm_sdk_devel"
$env:VS_VCVARS = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
.\build_hip_gfx1101.bat
```
Run the full unit test suite (**53 PASS / 1 SKIP**, 0 source warnings):
```powershell
$env:ROCBLAS_TENSILE_LIBPATH = "$env:ROCM_SDK\bin\rocblas\library"
.\build-hip-gfx1101\nc_unit_test.exe
```

### 2. Run OpenAI-Compatible HTTP Server (`:8080`)
Copy [`configs/strata-nemochonk-95b-chips-qtip2.json`](configs/strata-nemochonk-95b-chips-qtip2.json) (or [`configs/strata-nemochonk-95b-mxfp4.json`](configs/strata-nemochonk-95b-mxfp4.json) if not using a `.ncqtip` sidecar), fill in `<STRATA_DIR>`, `<MODELS_DIR>`, and `<ROCM_BIN>`, and run:
```powershell
python serve/nemochonk_server.py --engine strata --config configs/strata-nemochonk-95b-chips-qtip2.json --port 8080
```
**Optional 16 GB VRAM speed boost (`--cache-bias`)**: Base templates keep `--cache-bias 0.0` (100% lossless) by default. To enable the VRAM cache-biased router on 12–16 GB GPUs, either add `"--cache-bias", "0.05"` (or `"0.02"` for conservative tuning) before `"--serve"` in your config JSON, or set `$env:NCX_CACHE_BIAS = "0.05"` (`export NCX_CACHE_BIAS=0.05` on Linux).

### 3. Apply `q4_lite` / `flash_next` Patches (`Qwen4-35B` & `Flash-Next`)
Apply [`patches/strata-qwen4-flashnext-gfx1101.patch`](patches/strata-qwen4-flashnext-gfx1101.patch) (and [`patches/strata-qwen4-flashnext-reasoning-guards.patch`](patches/strata-qwen4-flashnext-reasoning-guards.patch) if applying incrementally) on top of upstream Strata, copy [`tuning/gfx1101-hipblaslt-100500.txt`](tuning/gfx1101-hipblaslt-100500.txt) into `<build_dir>/tuning/`, and verify with `reasoning_guards_test.exe`.

---

## Repository Structure / リポジトリ構成

- `engine/src/nemochonk/` — Modular AMD HIP (`gfx1101`) `strata-nemochonk` C++/HIP source (`0` compiler warnings):
  - `nc_engine.cu` / `nc_mixers.inl` / `nc_moe_dispatch.inl` — Core hybrid decode & Layer-First prefill engine
  - `nc_dsa_alloc.inl` / `nc_checkpoint.inl` — Unified DSA/LSA/IndexServe allocator & prefix checkpointing
  - `nc_lsa_indexserve.cuh` / `nc_hip_dsa_opt.cuh` / `nc_turboquant_sm86.cuh` — LSA-16, INT8 `K_index`, TurboQuant-4 KV
  - `nc_reasoning_guards.inl` — EAT, MTI, and Internal-State CUSUM guards
  - `nc_cli_parse.hpp` / `nc_config.hpp` — Single-source CLI flag parser (120 flags, incl. `--cache-bias`) & defaults
  - `nc_qtip_sm86.cuh` / `nc_hip_wmma_moe.cuh` / `nc_hip_gdp_fused.cuh` — RDNA3 Wave32 WMMA, QTIP v2 `u24`/`v_bfe_u32`, Fused GDP
  - `nc_unit_test.cpp` / `nc_kernel_tests.cu` — 54-case unit & kernel parity test suite (`53 PASS / 1 SKIP`)
- `tuning/gfx1101-hipblaslt-100500.txt` — Calibrated RX 7800 XT (`gfx1101`) hipBLASLt GEMM tuning table (28 shapes, 0 fallbacks)
- `serve/nemochonk_server.py` — Zero-dependency OpenAI-compatible HTTP server (SSE streaming, Tekken v15, native tool calling, `reasoning_content`)
- `patches/` — RX 7800 XT (`gfx1101`) + Internal CUSUM / GDN-safe EAT + Strata `v0.2.47` patches for `q4_lite` (`Qwen4-35B`) & `flash_next` (`Swift-Qwen3.8`)
- `configs/` — Sanitized production config templates (zero personal paths)
- `tools/` — QTIP v2 HIP Viterbi encoder (`tools/qtip_proto/`) & L3 JA-48K draft vocab builder (`tools/make_qwen4_ja_draft_vocab.py`)
- `docs/` — [HISTORY.md](docs/HISTORY.md) (Phase 0–9 progression) & [FORK_BENCH_REPORT_QWEN4.md](docs/FORK_BENCH_REPORT_QWEN4.md)
- `build_hip_gfx1101.bat` — Configurable Windows ROCm HIP build script

---

## Credits & Upstream

Built on top of:
- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — Strata hybrid MoE inference engine
- **[alesha-pro/Strata (`mistral5-nano-sm86`)](https://github.com/alesha-pro/Strata)** — Original CUDA `strata-nemochonk` engine
- **[synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF)** — MXFP4_MOE GGUF with intact `blk.40` MTP & DSA indexer
- **[@GradyCheung](https://github.com/GradyCheung)** — Linux RX 7800 XT reproducibility testing and `--conversation-cache-mib 0` TTM stall diagnosis ([Issue #1](https://github.com/dai8647/RedStrata/issues/1))

See [LICENSE](LICENSE).
