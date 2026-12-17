# piifilterc (`pf`)

High-throughput C + Objective-C implementation of OpenAI's
[privacy-filter](https://github.com/openai/privacy-filter) (1.5B-param MoE,
50M active) with zero third-party runtime dependencies. On Apple Silicon, `pf`
automatically combines **Direct Apple Neural Engine (ANE)**, **custom Metal
GPU**, and **CPU SME2** execution into a two-tier conformal cascade — with a
built-in **OpenAI/Anthropic reversible privacy proxy** (including tool calls &
session-sticky vaults), **OpenAI Decision API**, **deterministic rules engine**,
**Prometheus `/metrics`**, and portable SIMD (`NEON`, `AVX2`, or scalar C) +
POSIX reverse proxy fallback on Linux and any host.

## System Architecture

```mermaid
flowchart TB
    IN["HTTP Server (kqueue Reactor + Bounded Workers: /redact, /v1/decisions, /v1/moderations, /v1/chat/completions, /v1/messages, /metrics) or CLI"]:::io
    TOK["o200k_base Tokenizer (cached BPE, bit-exact with tiktoken)"]:::io
    SC{"Exact 128-bit SegCache (4-way, 0.09 ms hit)"}:::cache

    subgraph T1 ["Tier 1: Apple Neural Engine (Double-Buffered Direct ANE + B=16 Micro-Batcher)"]
        direction LR
        ENG["8-Head Token + Byte-Polynomial Engram (67.1M INT8 mmap, NEON gather)"]:::mem
        ANE["4L ALiBi-CCAA + FactorEngram + 33-Class BIOES + Multi-Scale Decoupled FoK"]:::ane
        ENG --> ANE
    end

    DEC{"Conformal Cascade Gate (Clean Logit + Type-2 FoK + Cancellation)"}:::gate

    CLEAN["Clean Fast-Exit (0.50 ms HTTP, 0 GPU/CPU)"]:::clean
    DIRPII["Direct ANE 33-Class PII / Decision-Only (0 GPU/CPU)"]:::direct

    subgraph T2 ["Tier 2: 1.5B MoE Heavy Path (Only Ambiguous +/-256-Tok Slices)"]
        direction LR
        GPU["Metal GPU (BF16 GEMMs + Full FP32 Banded GQA, ~108k tok/s)"]:::gpu
        SME["CPU SME2 BF16 / Portable SIMD (Concurrent HeteroQ / Fallback)"]:::cpu
    end

    VIT["Sparse O(33) BIOES Viterbi + Rules Engine (--rules) + Session-Sticky Vault (<PRIVATE_PERSON_1>)"]:::out
    OUT["Redacted JSON / Decision API / Streaming SSE Re-Hydrated Proxy (Text & Tool Calls) + Audit Log"]:::io

    IN --> TOK --> SC
    SC -->|"Cache hit"| VIT
    SC -->|"Miss"| ENG
    SC -->|"Miss"| ANE
    ANE --> DEC
    DEC -->|"Confident clean"| CLEAN --> VIT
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
| **`strict` (default)** | **`99.956%`** | `99.936%` | Conservative clean-skip + high-certainty direct ANE PII (`11.5%`); defers all borderline spans to the 1.5B MoE | Production PII redaction & LLM proxies |
| **`fast`** | `99.894%` | `99.848%` | Broader clean-skip and direct-PII fast-exit (`18.6%` of PII resolved 100% on ANE) | High-throughput APIs & log pipelines |
| **`turbo`** | `99.818%` | `99.770%` | Aggressive direct-PII fast-exit (`25.0%` direct PII; resolves `50.8%` of 55%-PII traffic 100% on ANE) | Ultra-low-latency guardrails & bulk screening |
| `ultra` | `99.99%+` | `99.99%+` | Ultra-conservative clean-skip only (zero direct ANE PII; every flagged span goes to 1.5B) | Maximum-conservatism compliance |

Use `--no-screen` to always run the full 1.5B Metal+SME2 model, or `--exact` for
bit-identical output with the reference CPU implementation.

## Benchmarks (Apple M4 Max, High Power Mode)

Paired end-to-end throughput (`tok/s` and `req/s`) comparing `pf` against the
original CPU-only SME2+int8 baseline (`pf_orig`). HTTP rows measure **100%
unique uncached requests (`--no-seg-cache`, ~71 tok/req)** unless noted. See
[docs/benchmarks.md](docs/benchmarks.md) for per-category accuracy, `C=256`
reactor scaling, and additional hardware benchmarks.

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` (Metal+SME2) | **`./pf` default (`strict`, `99.96%` F1)** | `./pf --screen-mode fast` (`99.89%` F1) | `./pf --screen-mode turbo` (`99.82%` F1) |
|---|---:|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `19.88 ms` | `8.16 ms` | **`0.50 ms` (`39.8×`)** | **`0.50 ms` (`39.8×`)** | **`0.51 ms` (`39.0×`)** |
| **HTTP `C=32` clean (uncached)** | `33.7k tok/s` (`477 req/s`) | `64.2k tok/s` (`906 req/s`) | **`197.7k tok/s` (`2,792 req/s`, `5.9×`)** | **`215.6k tok/s` (`3,044 req/s`, `6.4×`)** | **`277.1k tok/s` (`3,912 req/s`, `8.2×`)** |
| **HTTP `C=32` 10%-PII (uncached)** | `34.1k tok/s` (`472 req/s`) | `65.4k tok/s` (`906 req/s`) | **`159.0k tok/s` (`2,201 req/s`, `4.7×`)** | **`184.6k tok/s` (`2,555 req/s`, `5.4×`)** | **`200.4k tok/s` (`2,774 req/s`, `5.9×`)** |
| **HTTP `C=32` 5-turn chat (`SegCache`)** | `42.2k tok/s` (`235 req/s`) | `198.4k tok/s` (`1,107 req/s`) | **`504.0k tok/s` (`2,812 req/s`, `11.9×`)** | **`589.5k tok/s` (`3,289 req/s`, `14.0×`)** | **`662.5k tok/s` (`3,696 req/s`, `15.7×`)** |
| **CLI 0% PII (2k docs, 141k tok)** | `38.6k tok/s` (`3.67 s`) | `71.1k tok/s` (`1.99 s`) | **`156.0k tok/s` (`0.91 s`, `4.0×`)** | **`170.0k tok/s` (`0.83 s`, `4.4×`)** | **`177.2k tok/s` (`0.80 s`, `4.6×`)** |
| **CLI 10% PII (2k docs, 144k tok)** | `38.7k tok/s` (`3.74 s`) | `70.5k tok/s` (`2.05 s`) | **`139.1k tok/s` (`1.04 s`, `3.6×`)** | **`147.1k tok/s` (`0.98 s`, `3.8×`)** | **`165.4k tok/s` (`0.87 s`, `4.3×`)** |
| **CLI Unseen 55% PII (8.2k docs, 1.39M tok)** | `43.2k tok/s` (`32.08 s`) | `73.1k tok/s` (`18.95 s`) | **`121.8k tok/s` (`11.38 s`, `2.8×`)** | **`136.8k tok/s` (`10.13 s`, `3.2×`)** | **`143.3k tok/s` (`9.67 s`, `3.3×`)** |
| **CLI Unseen Clean (3.7k docs, 815k tok)** | `39.9k tok/s` (`20.45 s`) | `68.0k tok/s` (`11.99 s`) | **`186.1k tok/s` (`4.38 s`, `4.7×`)** | **`233.4k tok/s` (`3.49 s`, `5.9×`)** | **`254.0k tok/s` (`3.21 s`, `6.4×`)** |

- **High-concurrency `kqueue` reactor (`C=256`, 64 workers, `0` errors):** sustains **`258.1k tok/s` (`3,645 req/s`)** on uncached clean traffic and **`2.71M tok/s` (`15,140 req/s`, `p50 3.4 ms`)** on 5-turn chat (`SegCache`).
- **Decision-only fast path (`POST /v1/decisions`, `tier="decision_only"`, 100% ANE / 0 GPU):** reaches **`329.2k tok/s` (`4,556 req/s` uncached, `p50 6.0 ms`)** at `C=32` on 10%-PII traffic (mode-invariant since all requests stay on ANE).
- **Zero accuracy compromise:** `--no-screen` Metal BF16+FP32 achieves higher
  exact agreement than `pf_orig` (`98.00%` vs `97.45%`); `--exact` is
  bit-identical to the reference CPU path.
- **Unseen cascade accuracy (8,183 docs, 21,733 spans):** **`99.956%` F1** in
  `strict` (`99.936%` recall), **`99.894%`** in `fast`, and **`99.818%`** in
  `turbo` (`50.8%` of 55%-PII docs resolved 100% on ANE).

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

*(Or install via Homebrew: `brew install --HEAD Formula/pf.rb && pf-setup --no-build`. Non-Apple-Silicon / Linux hosts automatically skip ANE weights and run on SIMD CPU with the built-in POSIX HTTP/1.1 reverse proxy.)*

### 2. Run the HTTP/1.1 Server, Decision API, or Reversible LLM Proxy

```sh
./pf --serve 8080 --rules rules.json --audit-log audit.jsonl
```

```sh
# 1. Drop-in Reversible OpenAI / Anthropic Reverse Proxy (text + tool calls + SSE streaming!)
#    Pass X-PF-Session-Id to keep <PRIVATE_PERSON_1> consistent across multi-turn chats & tool calls.
OPENAI_BASE_URL=http://127.0.0.1:8080/v1
ANTHROPIC_BASE_URL=http://127.0.0.1:8080

# 2. OpenAI-compatible Decision / Guardrail API (batched input[], policies, System-1 decision_only)
curl -s localhost:8080/v1/decisions -d '{
  "input": ["Normal tech question", "My API key is sk-live-99fKq2"],
  "policy": "redact", "block_categories": ["secret"], "include_redacted": true}'

# 3. Session-Sticky Reversible Vault Redaction + Re-hydration
curl -s -H "X-PF-Session-Id: chat-42" "localhost:8080/redact?vault=1" \
  -d '{"text":"Email Maya Chen at maya@example.com"}'
# -> {"text":"Email <PRIVATE_PERSON_1> at <PRIVATE_EMAIL_1>","vault":{"<PRIVATE_PERSON_1>":"Maya Chen","<PRIVATE_EMAIL_1>":"maya@example.com"}}
curl -s -H "X-PF-Session-Id: chat-42" localhost:8080/rehydrate \
  -d '{"text":"Sent to <PRIVATE_PERSON_1> (<PRIVATE_EMAIL_1>)."}'
# -> {"text":"Sent to Maya Chen (maya@example.com)."}
```

| Endpoint | Behavior |
|---|---|
| `POST /redact` | Masks `"text"` / `"texts[*]"` (add `?vault=1` or `"vault":true` for indexed placeholders + `"vault"` map; add `X-PF-Session-Id` for multi-turn consistency) |
| `POST /redact/openai` | Masks `messages[*].content` (string or `parts[].text`) and `tool_calls[*].function.arguments` (supports `?vault=1` & `X-PF-Session-Id`) |
| `POST /redact/anthropic` | Masks `system` / `system[*].text`, `messages[*].content`, `tool_result` content, and `tool_use` `input` fields (supports `?vault=1` & `X-PF-Session-Id`) |
| `POST /rehydrate` | Restores indexed `<PRIVATE_*_N>` placeholders using a `"vault"` map or `X-PF-Session-Id` session store in O(N) C |
| `POST /v1/moderations` | OpenAI Moderations-compatible batch endpoint (`input: string \| string[]` → `flagged`, `categories`, `category_scores`) |
| `POST /v1/decisions` | Guardrail Decision API (`decision: allow\|redact\|block`, `tier: cache\|ane\|ane_direct\|moe`, `tier="decision_only"`, `block_categories`, optional `include_redacted` / `include_spans`) |
| `POST /v1/chat/completions` | Transparent reversible OpenAI reverse proxy (redacts messages & tool arguments, forwards to `--upstream`, re-hydrates JSON & token-split SSE text + `tool_calls` arguments in real time!) |
| `POST /v1/messages` | Transparent reversible Anthropic reverse proxy (redacts messages & `tool_use`/`tool_result`, forwards to `--upstream`, re-hydrates JSON & token-split SSE `text` + `partial_json` in real time!) |
| `GET /metrics` | Prometheus `text/plain; version=0.0.4` counters & gauges (`pf_requests_total`, `pf_tokens_total`, `pf_seg_cache_hits_total`, `pf_ane_batches_total`, `pf_session_vaults_active`, etc.) |
| `GET /health`, `GET /stats` | Health check and live JSON counters (`forwards`, `ane_batches`, `seg_cache_hits`, `cancelled`, `timed_out`, `decisions`, `session_vaults`) |

All HTTP routes support **exact 128-bit `SegCache`** (`--no-seg-cache` to disable),
**deterministic `--rules rules.json`** allowlists/denylists, **zero-PII `--audit-log`**,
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
| **Linux (x86-64 / Graviton)** | `AVX2+FMA` or `NEON+BFDOT` (or scalar C) + bounded pthread pool + portable POSIX HTTP/1.1 reverse proxy (`cc -O3 -std=c11 -march=native -pthread -o pf pf.c -lm`) |

## Common Flags

```text
./pf --serve 8080          # start HTTP/1.1 server, Decision API & reverse proxy
./pf --workers 64          # bounded HTTP worker pool size (default 64; paired with kqueue on macOS)
./pf --upstream URL        # custom upstream base URL for /v1/chat/completions & /v1/messages
./pf --rules rules.json    # deterministic regex/literal allowlist & custom denylist rules
./pf --session-ttl 1800    # X-PF-Session-Id vault TTL in seconds (default 1800)
./pf --audit-log audit.log # zero-PII JSONL audit log (counts, categories, tier, latency — never raw text)
./pf --lines -f file       # packed batch mode (one document per line; add --seg-cache to dedup)
./pf -j "text"             # JSONL output with byte offsets
./pf --vault "text"        # indexed placeholders (<PRIVATE_PERSON_1>) + JSON vault map
./pf --stats               # print ANE / Metal / SME2 timing breakdown on stderr
./pf --screen-mode M       # ANE preset: ultra | strict (default) | fast | turbo
./pf --no-screen           # bypass ANE cascade (always run full 1.5B model)
./pf --exact               # bit-identical reference-matching BFDOT CPU path
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — Direct ANE 4L-CCAA + 8-head Byte-Polynomial Engram cascade, multi-scale Decoupled FoK, double-buffered `IOSurface` pipelining, `kqueue` reactor, `SegCache`, session-sticky vaults, tool-call SSE proxy, rules engine, Metal BF16+FP32 GPU, and SME2 kernels.
- [docs/benchmarks.md](docs/benchmarks.md) — Full M4 Max paired High Power Mode benchmarks, `C=256` reactor scaling, unseen `test.bin` F1/recall tables, `CASE` vs `--skip-beta`, `--slice-pad` study, and M2 Air & reference `opf` comparisons.
- [docs/training.md](docs/training.md) — Offline distillation, counterfactual dataset generation, and FoK calibration for the ANE cascade.
- [docs/tuning.md](docs/tuning.md) — Complete CLI/env reference, `--rules` schema, portability builds, and approximate modes (`--trim`, `--case-beta`, `--skip-beta`, `--slice-pad`, `--int8`).

Categories: `account_number`, `private_address`, `private_date`,
`private_email`, `private_person`, `private_phone`, `private_url`, `secret`.

Not an anonymization guarantee — see OpenAI's model card for limitations.
Apache 2.0, same as the model.
