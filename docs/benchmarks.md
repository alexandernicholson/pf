# Benchmarks

## 1. Apple M4 Max (High Power Mode)

Machine: MacBook Pro M4 Max (12P+4E CPU cores, 2× SME2, 40-core Apple9 GPU,
16-core ANE, 128 GB unified memory, High Power Mode). `pf_orig` is the CPU-only
SME2+int8 baseline without Metal GPU, ANE cascade, `kqueue` reactor, or
`SegCache`.

### HTTP Server & CLI End-to-End Throughput

HTTP rows measure **100% unique uncached requests (`--no-seg-cache`, ~71
tok/req)** unless noted. CLI rows report warmed multi-run medians.

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` (Metal+SME2) | **`./pf` default (`strict`, `99.96%` F1)** | `./pf --screen-mode fast` (`99.89%` F1) | `./pf --screen-mode turbo` (`99.82%` F1) |
|---|---:|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `19.88 ms` | `8.16 ms` | **`0.50 ms` (`39.8×`)** | **`0.50 ms` (`39.8×`)** | **`0.51 ms` (`39.0×`)** |
| **HTTP `C=32` clean (uncached)** | `33.7k tok/s` (`477 req/s`, `66.9 ms`) | `64.2k tok/s` (`906 req/s`, `35.0 ms`) | **`197.7k tok/s` (`2,792 req/s`, `3.1 ms`)** | **`215.6k tok/s` (`3,044 req/s`, `4.6 ms`)** | **`277.1k tok/s` (`3,912 req/s`, `3.5 ms`)** |
| **HTTP `C=32` 10%-PII (uncached)** | `34.1k tok/s` (`472 req/s`, `67.8 ms`) | `65.4k tok/s` (`906 req/s`, `35.2 ms`) | **`159.0k tok/s` (`2,201 req/s`, `3.8 ms`)** | **`184.6k tok/s` (`2,555 req/s`, `3.7 ms`)** | **`200.4k tok/s` (`2,774 req/s`, `3.1 ms`)** |
| **HTTP `C=32` 5-turn chat (`SegCache`)** | `42.2k tok/s` (`235 req/s`, `135.9 ms`) | `198.4k tok/s` (`1,107 req/s`, `27.9 ms`) | **`504.0k tok/s` (`2,812 req/s`, `1.5 ms`)** | **`589.5k tok/s` (`3,289 req/s`, `1.0 ms`)** | **`662.5k tok/s` (`3,696 req/s`, `2.4 ms`)** |
| **CLI 0% PII (2k docs, 141k tok)** | `38.6k tok/s` (`3.67 s`) | `71.1k tok/s` (`1.99 s`) | **`156.0k tok/s` (`0.91 s`, `4.0×`)** | **`170.0k tok/s` (`0.83 s`, `4.4×`)** | **`177.2k tok/s` (`0.80 s`, `4.6×`)** |
| **CLI 10% PII (2k docs, 144k tok)** | `38.7k tok/s` (`3.74 s`) | `70.5k tok/s` (`2.05 s`) | **`139.1k tok/s` (`1.04 s`, `3.6×`)** | **`147.1k tok/s` (`0.98 s`, `3.8×`)** | **`165.4k tok/s` (`0.87 s`, `4.3×`)** |
| **CLI Unseen 55% PII (8.2k docs, 1.39M tok)** | `43.2k tok/s` (`32.08 s`) | `73.1k tok/s` (`18.95 s`) | **`121.8k tok/s` (`11.38 s`, `2.8×`)** | **`136.8k tok/s` (`10.13 s`, `3.2×`)** | **`143.3k tok/s` (`9.67 s`, `3.3×`)** |
| **CLI Unseen Clean (3.7k docs, 815k tok)** | `39.9k tok/s` (`20.45 s`) | `68.0k tok/s` (`11.99 s`) | **`186.1k tok/s` (`4.38 s`, `4.7×`)** | **`233.4k tok/s` (`3.49 s`, `5.9×`)** | **`254.0k tok/s` (`3.21 s`, `6.4×`)** |

- **High-concurrency `kqueue` reactor (`C=256`, 64 workers, `0` errors):**
  - Uncached clean (`--no-seg-cache`): **`258.1k tok/s` (`3,645 req/s`, `p50 56.8 ms`)**
  - 5-turn OpenAI chat (`SegCache`, 179.2 tok/req): **`2.71M tok/s` (`15,140 req/s`, `p50 3.4 ms`)**
- **Decision-only fast path (`POST /v1/decisions`, `tier="decision_only"`, 100% ANE / 0 GPU):** **`329.2k tok/s` (`4,556 req/s` uncached, `p50 6.0 ms`)** at `C=32` on 10%-PII traffic (mode-invariant since all requests stay on ANE).
- **Direct ANE single-doc PII:** `"Call Maya Chen at +1 (415) 555-0124 or maya@example.com"` resolves 100% on ANE in **`0.5 ms`** (`0` GPU/CPU MoE forwards).
- **Direct `_ANEClient` raw throughput:** `B=1` `0.41 ms` (`625k tok/s`), `B=16` `6.59 ms` (`621k tok/s`). Double-buffered `IOSurface` pipelining keeps exposed CPU `prep` around `~10 ms` across 1.39M tokens (`~110 ms` unpipelined). Weight-only INT8 (`W8A16`) matches FP16 speed (`350.1 ms` vs `348.3 ms` on 1,000 docs) because the `4.6 MiB` FP16 graph already fits in on-chip ANE SRAM, so `pf` ships clean FP16.
- **Long-doc window-level selective routing** (13,623-tok haystack with 1 buried email): **79.3% of tokens skipped inside a single flagged doc** (`Metal GPU 151.6 ms → 43.8 ms`, `3.46×`), 100% character-identical to `--no-screen`.

### Unseen Cascade Accuracy (`test.bin`: 8,183 Docs, 21,733 Spans)

Evaluated strictly out-of-sample against the frozen 1.5B `openai/privacy-filter` teacher:

| Mode | Cascade F1 (vs 1.5B) | Span Recall | Clean Docs on ANE | Direct ANE PII (`FoK`) | Total Docs 100% on ANE *(at 55% PII)* |
|---|---:|---:|---:|---:|---:|
| **`strict` (default)** | **`99.956%`** | `99.936%` | `74.4%` | `11.5%` | `39.7%` |
| **`fast`** | **`99.894%`** | `99.848%` | `80.1%` | `18.6%` | `46.2%` |
| **`turbo`** | **`99.818%`** | `99.770%` | `82.2%` | `25.0%` | `50.8%` |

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
| 600 short docs via HTTP (`C=32`) | n/a | `43 docs/s` | `310 docs/s` (`2,792–3,912 req/s` w/ Metal+ANE) |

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
