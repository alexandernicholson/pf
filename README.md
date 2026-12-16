# piifilterc (`pf`)

High-throughput C + Objective-C implementation of OpenAI's
[privacy-filter](https://github.com/openai/privacy-filter) (1.5B-param MoE,
50M active) with zero third-party runtime dependencies. On Apple Silicon, `pf`
automatically combines **Direct Apple Neural Engine (ANE)**, **custom Metal
GPU**, and **CPU SME2** execution into a two-tier conformal cascade — falling
back cleanly to portable SIMD (`NEON`, `AVX2`, or scalar C) on any host.

## System Architecture

```mermaid
flowchart TB
    IN["HTTP /redact, /redact/openai, /redact/anthropic or CLI Input"]:::io
    TOK["o200k_base Tokenizer (cached BPE, bit-exact with tiktoken)"]:::io

    subgraph T1 ["Tier 1: Apple Neural Engine (Direct AppleNeuralEngine.framework, ~1.0M tok/s)"]
        direction LR
        ENG["Engram 6-Head N-Gram Memory (67.1M INT8 mmap, NEON gather)"]:::mem
        ANE["3L ALiBi-CCA + FactorEngram + 33-Class BIOES + 34th FoK Head"]:::ane
        ENG --> ANE
    end

    DEC{"Conformal Cascade Gate (Clean Logit + Type-2 FoK)"}:::gate

    CLEAN["Clean Fast-Exit (0.53 ms HTTP, 0 GPU/CPU)"]:::clean
    DIRPII["Direct ANE 33-Class PII (0 GPU/CPU)"]:::direct

    subgraph T2 ["Tier 2: 1.5B MoE Heavy Path (Only Ambiguous +/-256-Tok Slices)"]
        direction LR
        GPU["Metal GPU (BF16 GEMMs + Full FP32 Banded GQA, ~108k tok/s)"]:::gpu
        SME["CPU SME2 BF16 / Portable SIMD (Concurrent HeteroQ / Fallback)"]:::cpu
    end

    VIT["Sparse O(33) BIOES Viterbi + Span Redaction"]:::out
    OUT["Redacted JSON / Text Output"]:::io

    IN --> TOK --> ENG
    TOK --> ANE
    ANE --> DEC
    DEC -->|"Confident clean"| CLEAN --> OUT
    DEC -->|"Confident PII (FoK pass)"| DIRPII --> VIT
    DEC -->|"Ambiguous slices (coalesced >=32k tok)"| GPU
    DEC -->|"Ambiguous slices (hetero / fallback)"| SME
    GPU --> VIT
    SME --> VIT
    VIT --> OUT

    classDef io fill:#F1F5F9,stroke:#94A3B8,color:#1E293B,stroke-width:1.5px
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

## Latest Benchmarks (Apple M4 Max, High Power Mode)

Measured end-to-end vs original CPU `pf` (`pf_orig`, SME2+int8) and OpenAI's
bundled PyTorch `opf` (~244 tok/s, ~2 docs/s). See
[docs/benchmarks.md](docs/benchmarks.md) for historical M2 Air, CPU, and
`v1 → v2 → v3 → v3.5` progression numbers.

| Workload | `pf_orig` (SME2+int8) | `./pf --no-screen` (Metal+SME2) | **`./pf` default (`strict`, `99.96%` F1)** | `./pf --screen-mode fast` (`99.91%` F1) |
|---|---:|---:|---:|---:|
| **HTTP `C=1` clean** | `17.68 ms` | `7.49 ms` | **`0.53 ms` (`33×`)** | **`0.54 ms` (`33×`)** |
| **HTTP `C=32` clean** | `465 req/s` (`p50 67.7 ms`) | `936 req/s` (`33.9 ms`) | **`2,369 req/s` (`p50 5.8 ms`, `5.09×`)** | **`2,600 req/s` (`p50 7.3 ms`, `5.59×`)** |
| **HTTP `C=32` 10%-PII** | `478 req/s` (`p50 65.7 ms`) | `925 req/s` (`34.3 ms`) | **`2,035 req/s` (`p50 5.6 ms`, `4.26×`)** | **`2,206 req/s` (`p50 6.9 ms`, `4.62×`)** |
| **CLI 0% PII (2k docs)** | `3,648 ms` (`39k tok/s`) | `1,699 ms` (`83k`) | **`953 ms` (`148k`, `3.83×`, `100%` F1)** | **`777 ms` (`182k`, `4.69×`, `100%` F1)** |
| **CLI 10% PII (2k docs)** | `3,716 ms` (`F1 96.37%`) | `1,756 ms` (`F1 96.50%`) | **`1,083 ms` (`133k`, `3.43×`, `F1 96.68%`)** | **`904 ms` (`159k`, `4.11×`, `F1 97.23%`)** |
| **CLI 50% PII (2k docs)** | `4,122 ms` (`FN=13`) | `1,922 ms` (`FN=12`) | **`1,540 ms` (`101k`, `2.68×`, `FN=11`)** | **`1,484 ms` (`105k`, `2.78×`, `FN=11`)** |
| **CLI `batch_2k` (70% PII)** | `4,058 ms` (`97.45%` ex) | `1,891 ms` (`98.00%` ex) | **`1,694 ms` (`94k`, `97.85%` ex, `99.76%` F1)** | **`1,698 ms` (`94k`, `97.90%` ex)** |
| **Unseen Real Clean (815k tok)** | `19,265 ms` (`42k`) | `8,855 ms` (`92k`) | **`3,174 ms` (`257k`, `6.07×`)** | **`2,930 ms` (`278k`, `6.57×`; `thr 0`: `1,842 ms` / `10.46×`)** |

- **Zero accuracy compromise:** `--no-screen` Metal BF16+FP32 achieves higher
  exact agreement than `pf_orig` (`98.00%` vs `97.45%`); `--exact` is
  bit-identical to the reference CPU path.
- **Long-doc window routing:** On a 13.6k-token haystack with 1 buried email,
  `pf` skips **79.3%** of tokens inside the single flagged document (`3.46×`
  faster GPU) with character-identical output.

## Quick Start (HTTP Server — Recommended Default)

### 1. Build & Fetch Weights

```sh
make
mkdir -p model

# Base 1.5B teacher checkpoint + o200k_base tokenizer (openai/privacy-filter)
curl -L https://huggingface.co/openai/privacy-filter/resolve/main/original/config.json -o model/config.json
curl -L https://huggingface.co/openai/privacy-filter/resolve/main/original/model.safetensors -o model/model.safetensors
python3 -c "import tiktoken,base64; e=tiktoken.get_encoding('o200k_base'); \
  open('model/o200k_base.tiktoken','wb').writelines(base64.b64encode(t)+b' '+str(r).encode()+b'\n' \
  for t,r in sorted(e._mergeable_ranks.items(),key=lambda kv:kv[1]))"

# Prebuilt v3.5 ANE Engram-34+FoK cascade weights (~172 MiB, auto-detected on Apple Silicon)
hf download ctrltokyo/privacy-filter-ane-engram --local-dir model --exclude README.md
```

*(Hosted at [ctrltokyo/privacy-filter-ane-engram](https://huggingface.co/ctrltokyo/privacy-filter-ane-engram);
`pf` works without it on non-ANE / Linux hosts, or see
[docs/training.md](docs/training.md) to train your own.)*

### 2. Run the HTTP/1.1 Redaction Server

Loads weights once, pins them, and serves persistent HTTP/1.1 keep-alive
connections with adaptive dynamic batching — drop it directly in front of any
LLM API call as a local sanitizing proxy:

```sh
./pf --serve 8080
```

```sh
# Drop-in Anthropic / OpenAI proxy or generic JSON redaction
curl -s localhost:8080/redact/anthropic -d '{
  "model":"claude-sonnet-4-6",
  "messages":[{"role":"user","content":"my api key is sk-live-99fKq2"}]}'
# -> ... "content":"my api key is <SECRET>" ...
```

| Endpoint | Behavior |
|---|---|
| `POST /redact` | Masks `"text"` and `"texts[*]"` |
| `POST /redact/openai` | Masks `messages[*].content` (string or `parts[].text`) |
| `POST /redact/anthropic` | Masks `system` / `system[*].text` / `messages[*].content` |
| `GET /health` | `{"status":"ok"}` |
| `GET /stats` | JSON throughput, linger, and queue counters |

### 3. Quick CLI Example

```sh
$ ./pf "Call Maya Chen at +1 (415) 555-0124 or maya@example.com"
Call <PRIVATE_PERSON> at <PRIVATE_PHONE> or <PRIVATE_EMAIL>
```

Batch-redact newline-delimited files with packed streaming (`--lines`) or emit
JSON byte-offset spans (`-j`):

```sh
./pf --lines -f corpus.txt > redacted.txt
./pf -j "Email maya@example.com"
```

## Automatic Hardware Defaults

Zero flags required — `./pf` detects the host hardware at runtime and enables
the fastest accurate configuration automatically:

| Host | Default Runtime Path |
|---|---|
| **Apple M4+ (macOS)** | Direct ANE `v3.5` cascade (if assets present) + Metal BF16/FP32 GPU + concurrent CPU SME2 (`>= 32k` tok) + cached SME2 for short CLI (`< 512` tok) |
| **Apple M3 (macOS)** | Direct ANE cascade (if present) + Metal BF16/FP32 GPU |
| **Apple M1 / M2 (macOS)** | Direct ANE cascade (if present) + NEON `BFDOT` CPU (`--int8` opt-in) |
| **Linux (x86-64 / Graviton)** | `AVX2+FMA` or `NEON+BFDOT` (or scalar C) + pthread pool (`cc -O3 -std=c11 -march=native -pthread -o pf pf.c -lm`) |

## Common Flags

```text
./pf --serve 8080          # start HTTP/1.1 keep-alive redaction server
./pf --lines -f file       # packed batch mode (one document per line)
./pf -j "text"             # JSONL output with byte offsets
./pf --stats               # print ANE / Metal / SME2 timing breakdown on stderr
./pf --screen-mode M       # ANE preset: ultra | strict (default) | fast
./pf --no-screen           # bypass ANE cascade (always run full 1.5B model)
./pf --exact               # bit-identical reference-matching BFDOT CPU path
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — Direct ANE `v3.5` Engram-34+FoK cascade, Metal BF16+FP32 GPU kernels, SME2 & INT8 kernels, tokenizer, and sparse BIOES Viterbi.
- [docs/benchmarks.md](docs/benchmarks.md) — Full M4 Max progression (`v1 → v2 → v3 → v3.5`), unseen `test.bin` F1/recall tables, historical M2 Air & CPU `opf` benchmarks.
- [docs/training.md](docs/training.md) — Offline distillation & `ArtDistill` reproduction for the `v3.5` ANE cascade.
- [docs/tuning.md](docs/tuning.md) — Complete CLI/env reference, portability builds, and approximate modes (`--trim`, `--skip-beta`, `--int8`).

Categories: `account_number`, `private_address`, `private_date`,
`private_email`, `private_person`, `private_phone`, `private_url`, `secret`.

Not an anonymization guarantee — see OpenAI's model card for limitations.
Apache 2.0, same as the model.
