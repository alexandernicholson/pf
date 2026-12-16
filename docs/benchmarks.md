# Benchmarks & Historical Progression

## 1. Apple M4 Max (High Power Mode) — Full `v1 → v2 → v3 → v3.5 → v4` Progression

Machine: MacBook Pro M4 Max (12P+4E CPU cores, 2× SME2, 40-core Apple9 GPU,
16-core ANE, 128 GB unified memory, High Power Mode). `pf_orig` is the original
SME2+int8 CPU implementation prior to Metal, caching, and ANE work.

### Multi-Density CLI & Live HTTP `--serve`

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` (Metal+SME2 BF16) | `v1` ANE (`2L C=192`) | `v2` ANE (`3L C=256`) | `v3` ANE (`Engram-33`) | **`v3.5` ANE (`Engram-34+FoK`, paired)** |
|---|---:|---:|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `17.68 ms` | `7.49 ms` | `0.35–0.46 ms` | `0.37 ms` | `0.48 ms` | **`0.53 ms` strict / `0.54 ms` fast (`33×`)** |
| **HTTP `C=32` clean** | `465 req/s` (`67.7 ms`) | `936 req/s` (`33.9 ms`) | `1,643–1,768 req/s` | `2,127 req/s` strict / `2,766` fast | `2,931 req/s` strict | **`2,369 req/s` strict (`5.09×`) / `2,600 req/s` fast (`5.59×`)** |
| **HTTP `C=32` 10%-PII** | `478 req/s` (`65.7 ms`) | `925 req/s` (`34.3 ms`) | `1,325–1,367 req/s` | `1,756 req/s` strict / `2,242` fast | `2,236 req/s` strict | **`2,035 req/s` strict (`4.26×`) / `2,206 req/s` fast (`4.62×`)** |
| **CLI 0% PII (2k docs)** | `3,648 ms` (`39k`) | `1,699 ms` (`83k`) | — | `947 ms` strict / `637 ms` fast | `724 ms` strict / `604 ms` fast | **`953 ms` strict (`3.83×`) / `777 ms` fast (`4.69×`)** |
| **CLI 10% PII (2k docs)** | `3,716 ms` (`F1 96.37%`) | `1,756 ms` (`F1 96.50%`) | — | `995 ms` strict / `741 ms` fast | `833 ms` strict / `741 ms` fast | **`1,083 ms` strict (`3.43×`) / `904 ms` fast (`4.11×`, `F1 97.23%`)** |
| **CLI 50% PII (2k docs)** | `4,122 ms` (`FN=13`) | `1,922 ms` (`FN=12`) | — | `1,419 ms` strict / `1,347 ms` fast | `1,418 ms` strict / `1,395 ms` fast | **`1,540 ms` strict (`2.68×`, `FN=11`) / `1,484 ms` fast (`2.78×`)** |
| **CLI `batch_2k` (70% PII)** | `4,058 ms` (`97.45%` ex) | `1,891 ms` (`98.00%` ex) | — | — | `1,704 ms` (`97.85%` ex) | **`1,694 ms` strict (`94k`, `97.85%` ex) / `1,698 ms` fast (`97.90%` ex)** |
| **Unseen Real Clean (815k tok)** | `19,265 ms` (`42k`) | `8,855 ms` (`92k`) | `6,201 ms` strict (`3.11×`) | `5,680 ms` strict / `4,268 ms` fast | `3,108 ms` strict / `1,512 ms` thr 0 | **`3,174 ms` strict (`6.07×`) / `2,930 ms` fast (`6.57×`) / `1,842 ms` thr 0 (`10.46×`)** |

- **Long-doc window-level selective routing** (13,623-tok haystack with 1 buried email): **79.3% of tokens skipped inside a single flagged doc** (`Metal GPU 151.6 ms → 43.8 ms`, `3.46×`), 100% character-identical to `--no-screen`.
- **Direct `_ANEClient` raw throughput** (`B=16`, 4,096 tok/call): `v3` FP16 `4.066 ms` (`1.01M tok/s`) / M4 W8A8 `3.456 ms` (`1.19M tok/s`); `v3.5` (34-ch + FoK) FP16 `4.480 ms` (`0.91M tok/s`, `B=1` `0.302 ms`); `v4` (`4L CCAA C=256`, 8-head Byte-Polynomial Engram) FP16 `6.114 ms` (`0.67M tok/s`, `B=1` `0.391 ms`).

### `v4` Paired High Power Mode Summary (Track 1 + Track 2: Double-Buf ANE, `AneBatcher`, `SegCache`, OpenAI Decision API)

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` | **`v4 strict` (`99.965%` F1)** | `v4 fast` (`99.915%` F1) | `v4 turbo` (`99.797%` F1) |
|---|---:|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `17.56 ms` | `7.58 ms` | **`0.66 ms` (`26.6×`)** | **`0.64 ms` (`27.4×`)** | **`0.64 ms` (`27.4×`)** |
| **HTTP `C=32` clean (uncached)** | `483 req/s` (`65.5 ms`) | `927 req/s` (`34.3 ms`) | **`2,290 req/s` (`3.3 ms`, `4.74×`)** | **`2,562 req/s` (`3.6 ms`, `5.30×`)** | **`2,949 req/s` (`3.2 ms`, `6.11×`)** |
| **HTTP `C=32` 10%-PII (uncached)** | `452 req/s` (`68.2 ms`) | `936 req/s` (`33.6 ms`) | **`1,819 req/s` (`3.7 ms`, `4.02×`)** | **`2,047 req/s` (`3.5 ms`, `4.53×`)** | **`2,272 req/s` (`3.6 ms`, `5.03×`)** |
| **HTTP `C=32` `/v1/decisions` (`ane`)** | `452 req/s` (`68.2 ms`) | `881 req/s` (`35.8 ms`) | **`3,406 req/s` (`9.4 ms`, `7.54×`)** | **`4,012 req/s` (`6.5 ms`, `8.88×`)** | **`3,490 req/s` (`9.6 ms`, `7.72×`)** |
| **HTTP `C=32` multi-turn (`SegCache`)** | `452 req/s` (`68.2 ms`) | `5,620 req/s` (`1.7 ms`) | **`5,976 req/s` (`1.2 ms`, `13.2×`)** | **`5,736 req/s` (`1.6 ms`, `12.7×`)** | **`5,806 req/s` (`1.6 ms`, `12.8×`)** |
| **Unseen Real Clean (815k tok)** | `19,744 ms` (`41.3k`) | `9,719 ms` (`83.9k`) | **`3,848 ms` (`211.9k`, `5.13×`)** | **`3,193 ms` (`255.3k`, `6.18×`)** | **`2,983 ms` (`273.4k`, `6.62×`)** |

- **Double-buffered ANE `IOSurface` pipelining:** reduced exposed CPU `prep` time on 815k tokens from **`110.8 ms → 2.9–5.2 ms`** (`~25×–38×`).
- **`--slice-pad` study on 3,651 real clean docs (815k tok):** `±256` (default) achieves `99.92%` doc-exact (`2` boundary FPs), `±192` `99.86%` (`3` FPs), `±128` `99.56%` (`16` FPs, `+27%` faster). Default kept at `256` for accuracy.
- **`CASE` (`--case-beta`) vs `--skip-beta` on `batch_2k.txt` (`--no-screen --metal`):** at `β=0.30`, `--case-beta` improves F1 by `+1.07 pp` over `--skip-beta` (`95.90%` vs `94.83%`, `84.7%` vs `81.9%` doc-exact); both remain opt-in (`default 0.0`).

### Unseen 8,183-Doc (`test.bin`, 21,733 Spans) Cascade Accuracy Progression

| Version | Standalone ANE 33-Class F1 | `strict` Clean FP (`Clean_ANE`) | `strict` Cascade F1 (`PII_direct`) | `fast` Clean FP (`Clean_ANE`) | `fast` Cascade F1 (`PII_direct`) |
|---|---:|---:|---:|---:|---:|
| `v1` (2L C=192, 15M tok) | n/a (9-ch) | `~36.2%` (`63.8%`) | `99.959%` span R (`0%`) | `~29.9%` (`70.1%`) | `99.894%` span R (`0%`) |
| `v2` (3L ALiBi C=256, 45M tok) | n/a (9-ch) | `41.30%` (`58.7%`) | `99.982%` span R (`0%`) | `29.06%` (`70.9%`) | `99.945%` span R (`0%`) |
| `v3` (Engram-33, 69M params) | `88.91%` | `29.55%` (`71.8%`) | `99.959%` (`6.6%`) | `22.27%` (`78.5%`) | `99.906%` (`16.0%`) |
| `v3.5` (ArtDistill + FoK-34) | `89.62%` | `29.94%` (`72.5%`) | `99.961%` (`5.7%` via FoK) | `21.14%` (`79.8%`) | `99.906%` (`10.3%` via FoK) |
| **`v4` (4L CCAA + 8-Head Byte-Engram)** | **`89.68%`** | **`29.77%` (`74.6%`)** | **`99.965%` (`9.8%` via FoK)** | **`22.35%` (`79.7%`)** | **`99.915%` (`14.8%` via FoK)** |

`v4` `turbo` mode on unseen `test.bin`: **`99.797%` F1** (`R = 99.729%`), `81.7%` `Clean_ANE`, **`22.2%` `PII_direct`** (`48.9%` of all 55%-PII docs handled 100% on ANE).

`v4` standalone per-category exact-span F1 on unseen `test.bin`:
`private_email 96.39%`, `private_phone 93.16%`, `private_date 92.94%`,
`private_url 92.85%`, `account_number 91.91%`, `private_address 87.76%`,
`private_person 87.38%` (`88.44%` precision), `secret 74.22%`.

### Metal + Heterogeneous SME2 (Without ANE Screening)

Paired runs on `batch_2k.txt` (2,000 diverse docs, 159,240 tokens, M4 Max High Power Mode):

| Mode | `email` CLI (121 tok) | `longdoc` wall (3,469 tok) | `batch2k` fwd | `batch2k` E2E wall | `decode` | Exact match (tag F1) |
|---|---:|---:|---:|---:|---:|---:|
| Original `pf` (SME2+int8) | `610.8 ms` | `735.4 ms` | `47.3k tok/s` | `4,058 ms` (`39.2k`) | `26.9 ms` | `97.45%` (`99.76%`) |
| `./pf --cpu` (cached SME2+int8) | **`45.8 ms`** | **`148.5 ms`** | `47.8k tok/s` | `3,650 ms` (`43.6k`) | **`1.1 ms`** | `97.45%` (`99.76%`) |
| `./pf --no-hetero --no-screen` (Metal BF16+FP32) | `62.7 ms` | `318.2 ms` | `103.2k tok/s` (`108k` GPU) | `2,048 ms` (`77.8k`) | `1.4 ms` | **`98.05%`** (`99.78%`) |
| **`./pf --no-screen`** (Metal+SME2 BF16) | `62.8 ms` | `309.8 ms` | **`118.7k tok/s`** | **`1,891 ms` (`84.2k`)** | `1.4 ms` | **`98.00%`** (`99.78%`) |

---

## 2. Historical Benchmarks vs OpenAI's Bundled `opf` Tool

### M4 Max CPU Baseline vs Reference `opf`

Reference is `opf` from [openai/privacy-filter](https://github.com/openai/privacy-filter)
(commit `f7f00ca`, PyTorch 2.15.0 CPU, 12 threads, no `torch.compile`). Inputs:
one 105-token email, one 2,904-token doc, and 150 short English docs
(PII-Masking-300k, mean 113 tokens).

| Workload | reference `opf` | `pf --exact` | `pf --cpu` (SME2+int8) |
|---|---|---|---|
| One email (105 tok), E2E | `7.5 s` | `0.58 s` (`13×`) | `0.69 s` (`11×`; `45.8 ms` cached) |
| One 2,904-token doc, E2E | `13.7 s` | `1.15 s` (`12×`) | `0.77 s` (`18×`; `148.5 ms` cached) |
| Same doc, inference only | `11.9 s` (`244 tok/s`) | `0.56 s` (`5,150 tok/s`, `21×`) | `0.08 s` (`36,000 tok/s`, `148×`) |
| 150 short docs, API loop vs `--lines` | `74.2 s` (`2.0 docs/s`) | `3.8 s` (`40 docs/s`, `20×`) | `1.1 s` (`135 docs/s`, `67×`) |
| 600 short docs via HTTP (`C=32`) | n/a | `43 docs/s` | `310 docs/s` (now `2,931 req/s` w/ Metal+ANE) |

**Reference agreement**: `pf --exact` matches PyTorch 2.15.0 on the email, long
doc, and 147/150 short docs (and PyTorch 2.12.1 on 148/150; every difference is
a near-tie label or single-character span edge).

### Original Run — MacBook Air M2 (8 cores, 24 GB, July 2026)

| Workload | reference `opf` | `pf` (BFDOT) | speedup |
|---|---|---|---|
| One email (107 tok), E2E | `7.7 s` | `1.0 s` | `~8×` |
| One 2,821-token doc, E2E | `80.5 s` | `3.0 s` | `~27×` |
| Same doc, inference only | `~73 s` (`39 tok/s`) | `1.9 s` (`1,659 tok/s`) | `~38×` |
| 156 short docs (`--lines`), E2E | `252.7 s` (144 docs loop) | `3.8 s` (`41 docs/s`) | `~70×` |
| HTTP server (`C=32`) | n/a | `55 docs/s` | — |

### M4 Max SME2 & INT8 CPU Microbenchmarks (6k Loghub Lines, 299k Tokens)

| Mode | norm+qkv | attn+router | experts | tok/s | lines/min |
|---|---:|---:|---:|---:|---:|
| `--exact` (BFDOT) | `5.7 s` | `6.0 s` | `40.5 s` | `5,717` | `6,900` |
| `--cpu --no-int8` (SME2 BF16) | `0.9 s` | `1.2 s` | `6.0 s` | `36,138` | `43,500` |
| `--cpu` (SME2 INT8 experts) | `0.9 s` | `1.3 s` | `4.1 s` | `46,851` | `56,400` |
| `--cpu --no-int8 --trim trim/w480.mask` | `0.9 s` | `1.2 s` | `4.6 s` | `43,676` | `52,600` |
| `--cpu --trim trim/w480.mask` | `0.9 s` | `1.3 s` | `3.1 s` | `55,243` | `66,500` |

Peak M4 Max CPU matrix engine ceilings: SME BF16/FP32 `4.8 TFLOPS`, SME INT8
`9.7 TOPS`, NEON INT8 `5.7 TOPS` (12 P-cores), NEON BF16 `0.7 TFLOPS`.

SME2 vs NEON attention (interleaved A/B, M4 Max):

| Eval set (mean tok/doc) | attn+router (NEON → SME) | tok/s (NEON → SME) |
|---|---:|---:|
| 6k loghub lines (50) | `1.87 → 1.70 s` | `33,339 → 34,013` (`1.02×`) |
| 1k English, PII-Masking-300k (112) | `1.06 → 0.72 s` | `29,795 → 32,772` (`1.10×`) |
| 1.5k Japanese (180) | `3.54 → 1.92 s` | `26,734 → 32,453` (`1.21×`) |

SME2 vs `--exact` agreement on held-out sets:

| Eval set | lines changed, int8 (`--no-int8`) | span F1 vs exact | char F1 vs gold: exact / `--no-int8` / int8 |
|---|---:|---:|---|
| 6k loghub lines | `2.3%` (`1.7%`) | `0.982` | (no gold) |
| 1k English, PII-Masking-300k | `0.8%` (`0.8%`) | `0.999` | `0.926 / 0.926 / 0.926` |
| 1.5k Japanese, openpii-1.5m ja + Sumi | `5.7%` (`4.0%`) | `0.991` | `0.796 / 0.797 / 0.796` |
