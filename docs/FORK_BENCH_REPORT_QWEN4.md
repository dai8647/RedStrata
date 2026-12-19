# Strata RX 7800 XT (`gfx1101`) 専用フォーク 最適化・ベンチマークレポート

作成日時: 2026-12-09 (JST)
対象環境: AMD Ryzen 5 5500 (6C/12T) / Radeon RX 7800 XT 16GB (`gfx1101`) / DDR4-2666 96GiB
対象モデル: `Qwen4-35B-A3B-Uncensored-ja-fixed-Q4_K_M.gguf` + MTP `mtp-rt-iq4nl-e45bb952` (`--max-context 65536`)

---

## 1. 成果サマリ（Before / After）

すべて隔離ポート `:18088`・ウォームアップ1回後の実測値。

### 決定論 A/B 比較（`temperature=0.0`）

| テスト項目 | Baseline (`0.1.76`) PP / Dec | Fork (`arm6`: RDNA23 Exact + q4_lite LT) PP / Dec | 変化（Dec / PP） |
|---|---:|---:|---:|
| **P1 日本語思考** (55 pt / 384 ct) | `107.2` / `76.3 tok/s` | **`117.5`** / **`84.7 tok/s`** | **Dec +11.0%** / PP +9.6% |
| **P2 Pythonコード** (59 pt / 512 ct) | `99.6` / `90.8 tok/s` | `98.9` / **`97.3 tok/s`** | **Dec +7.2%** |
| **P3 長文 Prefill** (4,679 pt) | `1631.8` / `60.7 tok/s` | **`1912.5`** / **`71.5 tok/s`** | **PP +17.2%** / **Dec +17.8%** |
| **P4 日本語散文** (64 pt) | `99.6` / `77.3 tok/s` | **`102.2`** / **`84.0 tok/s`** | **Dec +8.7%** / PP +2.6% |
| **起動時間** | `31.62 s` | `31.66 s` | 同等 |
| **ロード後空き VRAM** | `~1,550 MiB` | **`1,573 MiB`**（グラフ後 `1,479 MiB`） | 警告 0・余裕あり |

※ウォームキャッシュ時の2チャンク目実測では P1 `99.6 tok/s`、P2 `108.6 tok/s`、P4 `116.3 tok/s` を記録。

### 本番サンプリング確認（`temperature=0.7`）

| テスト項目 | Baseline (`0.1.76`) PP / Dec | Fork (`arm6`) PP / Dec | 変化 |
|---|---:|---:|---:|
| **P1 日本語思考** | `110.4` / `75.0 tok/s` | `107.5` / **`79.0 tok/s`** | **Dec +5.3%** |
| **P2 Pythonコード** | `100.7` / `76.7 tok/s` | `99.0` / **`85.4 tok/s`** | **Dec +11.3%** |
| **P3 長文 Prefill** | `1621.5` / `64.3 tok/s` | **`1861.8`** / **`67.4 tok/s`** | **PP +14.8%** / **Dec +4.8%** |
| **P4 日本語散文** | `98.9` / `73.5 tok/s` (302 ct) | **`126.2`** / `69.8 tok/s` (235 ct) | **PP +27.6%**（出力長差あり） |

---

## 2. 専用フォークで実施した内容

### A. C++ フォークパッチ（ブランチ `fork/rx7800xt-gfx1101` / commit `95c402a`）
ワークツリー: `C:\Users\dai86\Strata-fork-gfx1101`（`Strata-v0229-main` は無変更保全）

1. **`engine/include/strata/core/rdna23_opt.hpp`**: `Rdna23Card::Rx7800Xt` (`gfx1101`, 60CU, 16GB, PCI ID `0x747e`) を追加し RDNA3 最適化パスを有効化。
2. **`engine/src/program/generate.cpp`**: `Rx7800Xt` に RDNA3 向けの `STRATA_HC_UPMIX` / `STRATA_PF_HCDOWN` / `STRATA_GR_FUSED` / `STRATA_GDN_CHUNKED` 経路を適用。
3. **`engine/src/prefill/prefill.cpp`**: `Rx7800Xt` を RDNA3 prefill 共有判定に追加。
4. **`engine/src/q4lite/q4_rdna23.cu`**: `gfx1101` 用の RDNA3 `q4_lite` 最適化カーネルを有効化（自己診断 `max diff 1.07e-06` 通過）。
5. **`engine/src/core/mtp.cpp`**: 日本語トークンの MTP 受理率低下を防ぐため、`Rx7800Xt` ではデフォルトの語彙プレフィックス打ち切り（`0..49152`）を無効化（A/B 検証 `arm6` vs `arm9` で P1 `+2.7 tok/s`、P2 `+7.0 tok/s` の効果を確認）。

### B. `q4_lite` (`H=2048, FF=512`) 向け自前ビルド & 実機 hipBLASLt キャリブレーション
- TheRock ROCm `10.2.0` (`device-gfx1101`) + MSVC `14.44` で `-DSTRATA_GEOMETRY=q4_lite` を指定し `gfx1101` 専用バイナリをビルド（配置先: `C:\Users\dai86\Strata\build-hip-fork-gfx1101\`）。
- 公式チューニング表は `H=2560` (Flash-Next) 向けのみで `Qwen4-35B` (`H=2048`) の全12シェイプがフォールバックしていたため、`tune_hipblaslt.exe` で **RX 7800 XT 実機にて全28シェイプを新規キャリブレーション**（最大 **7.59倍** の GEMM 高速化、実運用 Prefill でのフォールバック `0` を確認）。
  - 保存先: `C:\Users\dai86\Strata\build-hip-fork-gfx1101\tuning\gfx1101-hipblaslt-100500.txt`

### C. 本番設定への反映とロールバック手順
- バックアップ: `C:\Users\dai86\Strata\strata-qwen4-35b-ja-fixed.json.bak-0176`
- 反映済み本番設定: `C:\Users\dai86\Strata\strata-qwen4-35b-ja-fixed.json`
  - `exe`: `C:/Users/dai86/Strata/build-hip-fork-gfx1101/strata.exe`
  - 追加 `env`: `STRATA_RDNA23=1`, `STRATA_RDNA23_EXACT=1`, `STRATA_HIPBLASLT_TUNING=C:/Users/dai86/Strata/build-hip-fork-gfx1101/tuning/gfx1101-hipblaslt-100500.txt`
- **1コマンドでのロールバック**:
  ```powershell
  Copy-Item C:\Users\dai86\Strata\strata-qwen4-35b-ja-fixed.json.bak-0176 C:\Users\dai86\Strata\strata-qwen4-35b-ja-fixed.json -Force
  ```
