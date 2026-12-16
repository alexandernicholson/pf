# piifilterc (`pf`)

High-throughput C + Objective-C implementation of OpenAI's
[privacy-filter](https://github.com/openai/privacy-filter) (1.5B-param MoE,
50M active) with zero third-party runtime dependencies. On Apple Silicon, `pf`
automatically combines **Direct Apple Neural Engine (ANE)**, **custom Metal
GPU**, and **CPU SME2** execution into a two-tier conformal cascade — with a
built-in **OpenAI/Anthropic reversible privacy proxy**, **OpenAI Decision API**,
and portable SIMD (`NEON`, `AVX2`, or scalar C) fallback on any host.

## System Architecture

```mermaid
flowchart TB
    IN["HTTP Server (/redact, /v1/decisions, /v1/moderations, /v1/chat/completions, /v1/messages) or CLI"]:::io
    TOK["o200k_base Tokenizer (cached BPE, bit-exact with tiktoken)"]:::io
    SC{"Exact 128-bit SegCache (4-way, 0.09 ms hit)"}:::cache

    subgraph T1 ["Tier 1: Apple Neural Engine (Double-Buffered Direct ANE + B=16 Micro-Batcher)"]
        direction LR
        ENG["8-Head Token + Byte-Polynomial Engram (67.1M INT8 mmap, NEON gather)"]:::mem
        ANE["4L ALiBi-CCAA + FactorEngram + 33-Class BIOES + Decoupled FoK"]:::ane
        ENG --> ANE
    end

    DEC{"Conformal Cascade Gate (Clean Logit + Type-2 FoK + Cancellation)"}:::gate

    CLEAN["Clean Fast-Exit (0.64 ms HTTP, 0 GPU/CPU)"]:::clean
    DIRPII["Direct ANE 33-Class PII / Decision-Only (0 GPU/CPU)"]:::direct

    subgraph T2 ["Tier 2: 1.5B MoE Heavy Path (Only Ambiguous +/-256-Tok Slices)"]
        direction LR
        GPU["Metal GPU (BF16 GEMMs + Full FP32 Banded GQA, ~108k tok/s)"]:::gpu
        SME["CPU SME2 BF16 / Portable SIMD (Concurrent HeteroQ / Fallback)"]:::cpu
    end

    VIT["Sparse O(33) BIOES Viterbi + Optional Reversible Vault (<PRIVATE_PERSON_1>)"]:::out
    OUT["Redacted JSON / Decision API / Streaming SSE Re-Hydrated Upstream Proxy"]:::io

    IN --> TOK --> SC
    SC -->|"Cache hit"| VIT
    SC -->|"Miss"| ENG
    SC -->|"Miss"| ANE
    ANE --> DEC
    DEC -->|"Confident clean"| CLEAN --> OUT
    DEC -->|"Confident PII (FoK pass) or tier=decision_only"| DIRPII --> VIT
    DEC -->|"Ambiguous slices (coalesced >=32k tok)"| GPU
    DEC -->|"Ambiguous slices (hetero / fallback)"| SME
    GPU --> VIT
    SME --> VIT
    VIT --> OUT

    classDef io fill:#F1F5F9,stroke:#94A3B8,color:#1E293B,stroke-width:1.5px
    classDef cache fill:#FEF9C3,stroke:#EAB308,color:#1E293B,stroke-width:1.5px
    classDef mem fill:#F3E8FF,stroke:#C084FC,color:#1E293B,stroke-width:1.5px
    classDef ane fill:#E8F4FD,stroke:#60A5FA,color:#1E293B,stroke-width:1.5px
    classDef gate fill:#FFF4E5,stroke:#FBBF24,color:#1E293B,stroke-width:1.5px
    classDef clean fill:#E6F7EC,stroke:#4ADE80,color:#1E293B,stroke-width:1.5px
    classDef direct fill:#E0F2FE,stroke:#38BDF8,color:#1E293B,stroke-width:1.5px
    classDef gpu fill:#FDE8EC,stroke:#F472B6,color:#1E293B,stroke-width:1.5px
    classDef cpu fill:#FEF3C7,stroke:#F59E0B,color:#1E293B,stroke-width:1.5px
    classDef out fill:#ECFDF5,stroke:#34D399,color:#1E293B,stroke-width:1.5px
    style T1 fill:#F8FAFF,stroke:#93C5FD,color:#1E293B,stroke-width:1.5px
    style T2 fill:#FFF7FA,stroke:#F9A8D4,color:#1E293B,stroke-width:1.5px
```

## Screening Modes

`pf` uses a two-tier conformal cascade: a fast Neural Engine (ANE) screener
handles clearly clean text and high-confidence PII directly, while deferring
ambiguous spans (`±256`-token slices) to the full 1.5B MoE model. Choose the
accuracy/speed operating point with `--screen-mode`:

| Mode | Cascade F1 (vs 1.5B) | Span Recall | Behavior | Best For |
|---|---:|---:|---|---|
| **`strict` (default)** | **`99.965%`** | `99.945%` | Conservative clean-skip + high-certainty direct ANE PII; defers all borderline spans to the 1.5B MoE | Production PII redaction & LLM proxies |
| **`fast`** | `99.915%` | `99.867%` | Broader clean-skip and direct-PII fast-exit (`~1.5×` more PII resolved on ANE) | High-throughput APIs & log pipelines |
| **`turbo`** | `99.797%` | `99.729%` | Aggressive direct-PII fast-exit (resolves ~49% of 55%-PII traffic 100% on ANE) | Ultra-low-latency guardrails & bulk screening |
| `ultra` | `99.99%+` | `99.99%+` | Ultra-conservative clean-skip only (zero direct ANE PII; every flagged span goes to 1.5B) | Maximum-conservatism compliance |

Use `--no-screen` to always run the full 1.5B Metal+SME2 model, or `--exact` for
bit-identical output with the reference CPU implementation.

## Benchmarks (Apple M4 Max, High Power Mode)

Paired end-to-end throughput (`tok/s` and `req/s`) comparing `pf` against the
original CPU-only SME2+int8 baseline (`pf_orig`). HTTP rows measure **100%
unique uncached requests (`--no-seg-cache`, ~71 tok/req)** unless noted. See
[docs/benchmarks.md](docs/benchmarks.md) for per-category accuracy and
additional hardware benchmarks.

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` (Metal+SME2) | **`./pf` default (`strict`, `99.97%` F1)** | `./pf --screen-mode fast` (`99.92%` F1) | `./pf --screen-mode turbo` (`99.80%` F1) |
|---|---:|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `17.56 ms` | `7.58 ms` | **`0.66 ms` (`26.6×`)** | **`0.64 ms` (`27.4×`)** | **`0.64 ms` (`27.4×`)** |
| **HTTP `C=32` clean (uncached)** | `34.2k tok/s` (`483 req/s`) | `65.7k tok/s` (`927 req/s`) | **`162.3k tok/s` (`2,290 req/s`, `4.7×`)** | **`181.5k tok/s` (`2,562 req/s`, `5.3×`)** | **`209.0k tok/s` (`2,949 req/s`, `6.1×`)** |
| **HTTP `C=32` 10%-PII (uncached)** | `32.2k tok/s` (`452 req/s`) | `66.8k tok/s` (`936 req/s`) | **`129.7k tok/s` (`1,819 req/s`, `4.0×`)** | **`146.0k tok/s` (`2,047 req/s`, `4.5×`)** | **`162.0k tok/s` (`2,272 req/s`, `5.0×`)** |
| **HTTP `C=32` 5-turn chat (`SegCache`)** | `41.2k tok/s` (`271 req/s`) | `141.3k tok/s` (`928 req/s`) | **`284.4k tok/s` (`1,867 req/s`, `6.9×`)** | **`318.7k tok/s` (`2,092 req/s`, `7.7×`)** | **`362.5k tok/s` (`2,380 req/s`, `8.8×`)** |
| **CLI 0% PII (2k docs, 141k tok)** | `38.5k tok/s` (`3.67 s`) | `77.2k tok/s` (`1.83 s`) | **`144.2k tok/s` (`0.98 s`, `3.7×`)** | **`158.2k tok/s` (`0.89 s`, `4.1×`)** | **`164.1k tok/s` (`0.86 s`, `4.3×`)** |
| **CLI 10% PII (2k docs, 144k tok)** | `35.7k tok/s` (`4.04 s`) | `78.1k tok/s` (`1.85 s`) | **`129.8k tok/s` (`1.11 s`, `3.6×`)** | **`143.1k tok/s` (`1.01 s`, `4.0×`)** | **`146.3k tok/s` (`0.98 s`, `4.1×`)** |
| **CLI Unseen 55% PII (8.2k docs, 1.39M tok)** | `41.3k tok/s` (`33.52 s`) | `101.8k tok/s` (`13.61 s`) | **`146.9k tok/s` (`9.44 s`, `3.6×`)** | **`157.7k tok/s` (`8.79 s`, `3.8×`)** | **`167.5k tok/s` (`8.28 s`, `4.1×`)** |
| **CLI Unseen Clean (3.7k docs, 815k tok)** | `41.3k tok/s` (`19.74 s`) | `83.9k tok/s` (`9.72 s`) | **`211.9k tok/s` (`3.85 s`, `5.1×`)** | **`255.3k tok/s` (`3.19 s`, `6.2×`)** | **`273.4k tok/s` (`2.98 s`, `6.6×`)** |

- **Decision-only fast path (`POST /v1/decisions`, `tier="decision_only"`, 100% ANE / 0 GPU):** reaches **`~260–288k tok/s` (`~3,600–4,012 req/s` uncached, `p50 6.5–9.4 ms`)** at `C=32` on 10%-PII traffic (identical across screening modes since all requests stay on ANE).
- **Zero accuracy compromise:** `--no-screen` Metal BF16+FP32 achieves higher
  exact agreement than `pf_orig` (`98.00%` vs `97.45%`); `--exact` is
  bit-identical to the reference CPU path.
- **Unseen cascade accuracy (8,183 docs, 21,733 spans):** **`99.965%` F1** in
  `strict` (`99.945%` recall), **`99.915%`** in `fast`, and **`99.797%`** in
  `turbo` (`48.9%` of 55%-PII docs resolved 100% on ANE).

## Quick Start (HTTP Server & Reverse Proxy — Recommended Default)

### 1. One-Command Build & Model Setup

`make setup` builds `./pf`, downloads `openai/privacy-filter` +
`o200k_base.tiktoken`, and on Apple Silicon automatically fetches the prebuilt
ANE Engram cascade from
[ctrltokyo/privacy-filter-ane-engram](https://huggingface.co/ctrltokyo/privacy-filter-ane-engram)
(uses `hf` if installed, or pure `curl` with zero Python dependencies):

```sh
make setup
```

*(Or install via Homebrew: `brew install --HEAD Formula/pf.rb && pf-setup --no-build`. Non-Apple-Silicon / Linux hosts automatically skip ANE weights and run on SIMD CPU.)*

### 2. Run the HTTP/1.1 Server, Decision API, or Reversible LLM Proxy

```sh
./pf --serve 8080
```

```sh
# 1. Drop-in Reversible OpenAI / Anthropic Reverse Proxy (streams SSE with real-time re-hydration!)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1  # redacts outbound, re-hydrates inbound JSON & SSE chunks
ANTHROPIC_BASE_URL=http://127.0.0.1:8080  # forwards x-api-key + anthropic-version verbatim

# 2. OpenAI-compatible Decision / Guardrail API (batched input[], policies, System-1 decision_only)
curl -s localhost:8080/v1/decisions -d '{
  "input": ["Normal tech question", "My API key is sk-live-99fKq2"],
  "policy": "redact", "block_categories": ["secret"], "include_redacted": true}'

# 3. Reversible Vault Redaction + Re-hydration
curl -s "localhost:8080/redact?vault=1" -d '{"text":"Email Maya Chen at maya@example.com"}'
# -> {"text":"Email <PRIVATE_PERSON_1> at <PRIVATE_EMAIL_1>","vault":{"<PRIVATE_PERSON_1>":"Maya Chen","<PRIVATE_EMAIL_1>":"maya@example.com"}}
```

| Endpoint | Behavior |
|---|---|
| `POST /redact` | Masks `"text"` / `"texts[*]"` (add `?vault=1` or `"vault":true` for indexed placeholders + `"vault"` map) |
| `POST /redact/openai` | Masks `messages[*].content` (string or `parts[].text`; supports `?vault=1`) |
| `POST /redact/anthropic` | Masks `system` / `system[*].text` / `messages[*].content` (supports `?vault=1`) |
| `POST /rehydrate` | Restores indexed `<PRIVATE_*_N>` placeholders using a `"vault"` map in O(N) C |
| `POST /v1/moderations` | OpenAI Moderations-compatible batch endpoint (`input: string \| string[]` → `flagged`, `categories`, `category_scores`) |
| `POST /v1/decisions` | Guardrail Decision API (`decision: allow\|redact\|block`, `tier: cache\|ane\|ane_direct\|moe`, `tier="decision_only"`, `block_categories`, optional `include_redacted` / `include_spans`) |
| `POST /v1/chat/completions` | Transparent reversible OpenAI reverse proxy (forwards to `--upstream`, default `https://api.openai.com`, re-hydrates JSON & token-split SSE chunks!) |
| `POST /v1/messages` | Transparent reversible Anthropic reverse proxy (forwards to `--upstream`, default `https://api.anthropic.com`, re-hydrates JSON & SSE chunks!) |
| `GET /health`, `GET /stats` | Health check and live JSON counters (`forwards`, `ane_batches`, `seg_cache_hits`, `cancelled`, `timed_out`, `decisions`) |

All HTTP routes support **exact 128-bit `SegCache`** (`--no-seg-cache` to disable),
**cooperative client-disconnect cancellation**, and **`X-Request-Timeout-Ms`**
deadline eviction (`408 Request Timeout`) before work reaches ANE or Metal GPU.

### 3. Quick CLI Example

```sh
$ ./pf "Call Maya Chen at +1 (415) 555-0124 or maya@example.com"
Call <PRIVATE_PERSON> at <PRIVATE_PHONE> or <PRIVATE_EMAIL>
```

Batch-redact newline-delimited files (`--lines`), emit JSON byte-offset spans
(`-j`), or emit indexed reversible vault JSON (`--vault`):

```sh
./pf --lines -f corpus.txt > redacted.txt
./pf -j "Email maya@example.com"
./pf --vault "Tell Maya Chen to email maya@example.com"
```

## Automatic Hardware Defaults

Zero flags required — `./pf` detects the host hardware at runtime and enables
the fastest accurate configuration automatically:

| Host | Default Runtime Path |
|---|---|
| **Apple M4+ (macOS)** | Direct ANE Engram cascade (if assets present) + Metal BF16/FP32 GPU + concurrent CPU SME2 (`>= 32k` tok) + cached SME2 for short CLI (`< 512` tok) |
| **Apple M3 (macOS)** | Direct ANE cascade (if present) + Metal BF16/FP32 GPU |
| **Apple M1 / M2 (macOS)** | Direct ANE cascade (if present) + NEON `BFDOT` CPU (`--int8` opt-in) |
| **Linux (x86-64 / Graviton)** | `AVX2+FMA` or `NEON+BFDOT` (or scalar C) + pthread pool (`cc -O3 -std=c11 -march=native -pthread -o pf pf.c -lm`) |

## Common Flags

```text
./pf --serve 8080          # start HTTP/1.1 server, Decision API & reverse proxy
./pf --upstream URL        # custom upstream base URL for /v1/chat/completions & /v1/messages
./pf --lines -f file       # packed batch mode (one document per line; add --seg-cache to dedup)
./pf -j "text"             # JSONL output with byte offsets
./pf --vault "text"        # indexed placeholders (<PRIVATE_PERSON_1>) + JSON vault map
./pf --stats               # print ANE / Metal / SME2 timing breakdown on stderr
./pf --screen-mode M       # ANE preset: ultra | strict (default) | fast | turbo
./pf --no-screen           # bypass ANE cascade (always run full 1.5B model)
./pf --exact               # bit-identical reference-matching BFDOT CPU path
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — Direct ANE 4L-CCAA + 8-head Byte-Polynomial Engram cascade, double-buffered `IOSurface` pipelining, `AneBatcher`, `SegCache`, reversible SSE proxy, Metal BF16+FP32 GPU, and SME2 kernels.
- [docs/benchmarks.md](docs/benchmarks.md) — Detailed M4 Max benchmark history, unseen `test.bin` F1/recall tables, `CASE` vs `--skip-beta`, `--slice-pad` study, and historical M2 Air & CPU `opf` benchmarks.
- [docs/training.md](docs/training.md) — Offline distillation & `ArtDistill` reproduction for the ANE cascade.
- [docs/tuning.md](docs/tuning.md) — Complete CLI/env reference, portability builds, and approximate modes (`--trim`, `--case-beta`, `--skip-beta`, `--slice-pad`, `--int8`).

Categories: `account_number`, `private_address`, `private_date`,
`private_email`, `private_person`, `private_phone`, `private_url`, `secret`.

Not an anonymization guarantee — see OpenAI's model card for limitations.
Apache 2.0, same as the model.
