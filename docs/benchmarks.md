# Benchmarks

## 1. Apple M4 Max (High Power Mode)

Machine: MacBook Pro M4 Max (12P+4E CPU cores, 2× SME2, 40-core Apple9 GPU,
16-core ANE, 128 GB unified memory, High Power Mode). `pf_orig` is the CPU-only
SME2+int8 baseline without Metal GPU, ANE cascade, or `SegCache`.

### HTTP Server & CLI End-to-End Throughput

HTTP rows measure **100% unique uncached requests (`--no-seg-cache`, ~71
tok/req)** unless noted.

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` (Metal+SME2) | **`./pf` default (`strict`, `99.97%` F1)** | `./pf --screen-mode fast` (`99.92%` F1) | `./pf --screen-mode turbo` (`99.80%` F1) |
|---|---:|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `17.56 ms` | `7.58 ms` | **`0.66 ms` (`26.6×`)** | **`0.64 ms` (`27.4×`)** | **`0.64 ms` (`27.4×`)** |
| **HTTP `C=32` clean (uncached)** | `34.2k tok/s` (`483 req/s`, `65.5 ms`) | `65.7k tok/s` (`927 req/s`, `34.3 ms`) | **`162.3k tok/s` (`2,290 req/s`, `3.3 ms`)** | **`181.5k tok/s` (`2,562 req/s`, `3.6 ms`)** | **`209.0k tok/s` (`2,949 req/s`, `3.2 ms`)** |
| **HTTP `C=32` 10%-PII (uncached)** | `32.2k tok/s` (`452 req/s`, `68.2 ms`) | `66.8k tok/s` (`936 req/s`, `33.6 ms`) | **`129.7k tok/s` (`1,819 req/s`, `3.7 ms`)** | **`146.0k tok/s` (`2,047 req/s`, `3.5 ms`)** | **`162.0k tok/s` (`2,272 req/s`, `3.6 ms`)** |
| **HTTP `C=32` 5-turn chat (`SegCache`)** | `41.2k tok/s` (`271 req/s`, `118.5 ms`) | `141.3k tok/s` (`928 req/s`, `34.1 ms`) | **`284.4k tok/s` (`1,867 req/s`, `4.0 ms`)** | **`318.7k tok/s` (`2,092 req/s`, `3.6 ms`)** | **`362.5k tok/s` (`2,380 req/s`, `3.3 ms`)** |
| **CLI 0% PII (2k docs, 141k tok)** | `38.5k tok/s` (`3.67 s`) | `77.2k tok/s` (`1.83 s`) | **`144.2k tok/s` (`0.98 s`, `3.7×`)** | **`158.2k tok/s` (`0.89 s`, `4.1×`)** | **`164.1k tok/s` (`0.86 s`, `4.3×`)** |
| **CLI 10% PII (2k docs, 144k tok)** | `35.7k tok/s` (`4.04 s`) | `78.1k tok/s` (`1.85 s`) | **`129.8k tok/s` (`1.11 s`, `3.6×`)** | **`143.1k tok/s` (`1.01 s`, `4.0×`)** | **`146.3k tok/s` (`0.98 s`, `4.1×`)** |
| **CLI Unseen 55% PII (8.2k docs, 1.39M tok)** | `41.3k tok/s` (`33.52 s`) | `101.8k tok/s` (`13.61 s`) | **`146.9k tok/s` (`9.44 s`, `3.6×`)** | **`157.7k tok/s` (`8.79 s`, `3.8×`)** | **`167.5k tok/s` (`8.28 s`, `4.1×`)** |
| **CLI Unseen Clean (3.7k docs, 815k tok)** | `41.3k tok/s` (`19.74 s`) | `83.9k tok/s` (`9.72 s`) | **`211.9k tok/s` (`3.85 s`, `5.1×`)** | **`255.3k tok/s` (`3.19 s`, `6.2×`)** | **`273.4k tok/s` (`2.98 s`, `6.6×`)** |

- **Decision-only fast path (`POST /v1/decisions`, `tier="decision_only"`, 100% ANE / 0 GPU):** **`~260–288k tok/s` (`~3,600–4,012 req/s` uncached, `p50 6.5–9.4 ms`)** at `C=32` on 10%-PII traffic (identical across screening modes since all requests stay on ANE).

- **Direct ANE single-doc PII:** `"Call Maya Chen at +1 (415) 555-0124 or maya@example.com"` resolves 100% on ANE in **`0.5 ms`** (`0.80 ms` HTTP `C=1`, `17 ms` warm CLI wall time, `0` GPU/CPU MoE forwards).
- **Direct `_ANEClient` raw throughput:** `B=1` `0.39 ms` (`655k tok/s`), `B=16` `6.11 ms` (`670k tok/s`). Double-buffered `IOSurface` pipelining reduces exposed CPU `prep` on 815k tokens from `110.8 ms` to `3–5 ms`.
- **Long-doc window-level selective routing** (13,623-tok haystack with 1 buried email): **79.3% of tokens skipped inside a single flagged doc** (`Metal GPU 151.6 ms → 43.8 ms`, `3.46×`), 100% character-identical to `--no-screen`.

### Unseen Cascade Accuracy (`test.bin`: 8,183 Docs, 21,733 Spans)

Evaluated strictly out-of-sample against the frozen 1.5B `openai/privacy-filter` teacher:

| Mode | Cascade F1 (vs 1.5B) | Span Recall | Clean Docs on ANE | Direct ANE PII | Total Docs 100% on ANE *(at 55% PII)* |
|---|---:|---:|---:|---:|---:|
| **`strict` (default)** | **`99.965%`** | `99.945%` | `74.6%` | `9.8%` | `38.8%` |
| **`fast`** | **`99.915%`** | `99.867%` | `79.7%` | `14.8%` | `44.0%` |
| **`turbo`** | **`99.797%`** | `99.729%` | `81.7%` | `22.2%` | `48.9%` |

Standalone ANE 33-class exact-span F1 (without the 1.5B teacher): **`89.68%`**
overall (`private_email 96.39%`, `private_phone 93.16%`, `private_date 92.94%`,
`private_url 92.85%`, `account_number 91.91%`, `private_address 87.76%`,
`private_person 87.38%`, `secret 74.22%`).

### Metal GPU & Heterogeneous SME2 Breakdown (Without ANE Screening)

Paired runs on `batch_2k.txt` (2,000 diverse docs, 159,240 tokens, M4 Max High Power Mode):

| Mode | `email` CLI (121 tok) | `longdoc` wall (3,469 tok) | `batch2k` fwd | `batch2k` E2E wall | `decode` | Exact match (tag F1) |
|---|---:|---:|---:|---:|---:|---:|
| `pf_orig` (SME2+int8) | `610.8 ms` | `735.4 ms` | `47.3k tok/s` | `4,058 ms` (`39.2k`) | `26.9 ms` | `97.45%` (`99.76%`) |
| `./pf --cpu` (cached SME2+int8) | **`45.8 ms`** | **`148.5 ms`** | `47.8k tok/s` | `3,650 ms` (`43.6k`) | **`1.1 ms`** | `97.45%` (`99.76%`) |
| `./pf --no-hetero --no-screen` (Metal BF16+FP32) | `62.7 ms` | `318.2 ms` | `103.2k tok/s` (`108k` GPU) | `2,048 ms` (`77.8k`) | `1.4 ms` | **`98.05%`** (`99.78%`) |
| **`./pf --no-screen`** (Metal+SME2 BF16) | `62.8 ms` | `309.8 ms` | **`118.7k tok/s`** | **`1,891 ms` (`84.2k`)** | `1.4 ms` | **`98.00%`** (`99.78%`) |

### Tuning Trade-Offs (`--slice-pad`, `--case-beta`)

- **`--slice-pad` on 3,651 real clean docs (815k tok):** `±256` (default) achieves `99.92%` doc-exact (`2` boundary FPs), `±192` `99.86%` (`3` FPs), `±128` `99.56%` (`16` FPs, `+27%` faster).
- **`CASE` (`--case-beta`) vs `--skip-beta` on `batch_2k.txt` (`--no-screen --metal`):** at `β=0.30`, `--case-beta` outperforms `--skip-beta` by `+1.07 pp` F1 (`95.90%` vs `94.83%`, `84.7%` vs `81.9%` doc-exact); both remain opt-in (`default 0.0`).

---

## 2. Comparison vs OpenAI's Reference `opf` (Python / PyTorch)

Reference is `opf` from [openai/privacy-filter](https://github.com/openai/privacy-filter)
(PyTorch 2.15.0 CPU, 12 threads, no `torch.compile`). Inputs: one 105-token
email, one 2,904-token doc, and 150 short English docs (PII-Masking-300k, mean
113 tokens).

| Workload | reference `opf` | `pf --exact` | `pf --cpu` (SME2+int8) |
|---|---|---|---|
| One email (105 tok), E2E | `7.5 s` | `0.58 s` (`13×`) | `0.69 s` (`11×`; `45.8 ms` cached) |
| One 2,904-token doc, E2E | `13.7 s` | `1.15 s` (`12×`) | `0.77 s` (`18×`; `148.5 ms` cached) |
| Same doc, inference only | `11.9 s` (`244 tok/s`) | `0.56 s` (`5,150 tok/s`, `21×`) | `0.08 s` (`36,000 tok/s`, `148×`) |
| 150 short docs, API loop vs `--lines` | `74.2 s` (`2.0 docs/s`) | `3.8 s` (`40 docs/s`, `20×`) | `1.1 s` (`135 docs/s`, `67×`) |
| 600 short docs via HTTP (`C=32`) | n/a | `43 docs/s` | `310 docs/s` (`2,290–2,949 req/s` w/ Metal+ANE) |

`pf --exact` matches PyTorch 2.15.0 on the email, long doc, and 147/150 short
docs (148/150 on PyTorch 2.12.1; every difference is a near-tie label or
single-character span edge).

### Apple M2 Air (8 cores, 24 GB — NEON `BFDOT` CPU)

| Workload | reference `opf` | `pf` (BFDOT) | Speedup |
|---|---|---|---|
| One email (107 tok), E2E | `7.7 s` | `1.0 s` | `~8×` |
| One 2,821-token doc, E2E | `80.5 s` | `3.0 s` | `~27×` |
| Same doc, inference only | `~73 s` (`39 tok/s`) | `1.9 s` (`1,659 tok/s`) | `~38×` |
| 156 short docs (`--lines`), E2E | `252.7 s` (144 docs loop) | `3.8 s` (`41 docs/s`) | `~70×` |
| HTTP server (`C=32`) | n/a | `55 docs/s` | — |

### M4 Max CPU Kernel Microbenchmarks (6k Loghub Lines, 299k Tokens)

| Mode | norm+qkv | attn+router | experts | tok/s | lines/min |
|---|---:|---:|---:|---:|---:|
| `--exact` (BFDOT) | `5.7 s` | `6.0 s` | `40.5 s` | `5,717` | `6,900` |
| `--cpu --no-int8` (SME2 BF16) | `0.9 s` | `1.2 s` | `6.0 s` | `36,138` | `43,500` |
| `--cpu` (SME2 INT8 experts) | `0.9 s` | `1.3 s` | `4.1 s` | `46,851` | `56,400` |

## 3. Adaptive HTTP Batching Profile (CPU SME2 Reference)

600 mixed-length requests (35% short logs, 45% medium tickets, 20% 200–700-tok
transcripts) via `POST /redact` on M4 Max CPU SME2+int8 (`--no-screen --cpu`,
188 tok/req):

| Concurrency | Throughput | p50 | p95 | Mean Batch Size |
|---:|---:|---:|---:|---:|
| `C=1` | `68 req/s` | `14.5 ms` | `20 ms` | `1.0` |
| `C=4` | `204 req/s` | `18 ms` | `27 ms` | `2.6` |
| `C=16` | `303 req/s` | `50 ms` | `78 ms` | `10.1` |
| `C=32` | `310 req/s` | `97 ms` | `155 ms` | `16.4` |
