#!/usr/bin/env python3
"""Phase 4-v2: Build ~25M fresh training tokens (total ~40M+ with v1 train_r1 + mine_pool),
strictly deduplicated against frozen calib.txt and test.txt, heavily enriched with
clean Wikipedia/FineWeb prose, code, structured logs, and multilingual PII."""
import hashlib
import os
import random
import re
from datasets import load_dataset
from build_corpus import clean_line, gen_synthetic

OUT_DIR = "train/data"


def load_seen_hashes(paths):
    seen = set()
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    seen.add(hashlib.sha1(s.encode("utf-8")).digest())
    return seen


def stream_hf_skip(repo, name, split, field, skip_rows, target_chars, min_chars=40, max_chars=2400):
    out = []
    got = 0
    skipped = 0
    try:
        ds = load_dataset(repo, name, split=split, streaming=True)
        for row in ds:
            if skipped < skip_rows:
                skipped += 1
                continue
            txt = row.get(field)
            if not isinstance(txt, str):
                continue
            txt = clean_line(txt, max_chars=max_chars)
            if len(txt) < min_chars:
                continue
            out.append(txt)
            got += len(txt)
            if got >= target_chars:
                break
    except Exception as e:
        print(f"  [warn] HF stream {repo} ({name}) failed: {e}")
    print(f"  loaded {repo} ({name or 'default'}, skip={skip_rows}): {len(out)} docs, {got/1e6:.2f}M chars")
    return out


def gen_extra_clean_logs(n: int, seed: int = 99991):
    """Hard-negative clean structured logs, telemetry, SQL, seq/doc prefixes, tables."""
    rng = random.Random(seed)
    sents = [
        "The distributed consensus protocol verifies checkpoint digests before advancing the commit index across active replicas.",
        "Latency percentiles remained stable under bursty traffic after tuning the socket receive buffer and connection pool limits.",
        "During quarterly capacity planning, engineering reviewed memory fragmentation metrics from the batch indexing pipeline.",
        "Compiler vectorization passes fused adjacent elementwise operations and eliminated redundant temporary allocations in hot loops.",
        "Please verify that the migration script handles idempotent retries cleanly when upstream storage returns transient timeouts.",
        "Architecture notes: the streaming decoder partitions input frames into fixed-size windows to bound peak working-set size.",
        "Telemetry aggregation flushed 12,480 histogram buckets to cold object storage with zero checksum mismatches.",
        "Kernel autotuning selected 32x32 threadgroup tiles with 2.5 KB SRAM per simdgroup for peak occupancy.",
    ]
    docs = []
    for i in range(n):
        m = i % 5
        if m == 0:
            docs.append(f"seq={i} doc={rng.randint(1,9999)} " + " ".join(rng.choice(sents) for _ in range(rng.randint(2, 5))))
        elif m == 1:
            docs.append(
                f"SELECT shard_id, count(*), avg(latency_ms) FROM metrics_{2020+i%6}_{1+i%12:02d} "
                f"WHERE status = 200 AND region IN ('us-east-1', 'eu-west-1', 'ap-northeast-1') "
                f"GROUP BY shard_id HAVING count(*) > {rng.randint(10,5000)} ORDER BY 2 DESC LIMIT 50;"
            )
        elif m == 2:
            docs.append(
                f"ts={1700000000+i*17} level=INFO svc=gateway-{i%8} trace={rng.getrandbits(64):016x} "
                f"span={rng.getrandbits(32):08x} route=/v2/items/{rng.randint(1,99999)} code=200 dur_us={rng.randint(50,18000)}"
            )
        elif m == 3:
            docs.append(
                f"Package update: llvm-19.{i%10}.{i%30}, clang-21.0.{i%12}, cmake-3.{25+i%6}.1, "
                f"rust-1.{75+i%12}.0 released {2021+i%5}-{1+i%12:02d}-{1+i%28:02d}. " + rng.choice(sents)
            )
        else:
            docs.append(" ".join(rng.choice(sents) for _ in range(rng.randint(3, 8))))
    return docs


def main():
    seen = load_seen_hashes([
        f"{OUT_DIR}/train_r1.txt", f"{OUT_DIR}/mine_pool.txt",
        f"{OUT_DIR}/calib.txt", f"{OUT_DIR}/test.txt",
    ])
    print(f"Loaded {len(seen):,} existing doc hashes (strict zero-leakage dedup against calib/test)")

    pool = []
    # Heavy clean English Wikipedia + FineWeb-Edu (the #1 clean-FP domain: public figures, dates, places!)
    pool += stream_hf_skip("wikimedia/wikipedia", "20231101.en", "train", "text", 0, 26_000_000, 80, 2400)
    pool += stream_hf_skip("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 12000, 22_000_000, 80, 2400)
    # Fresh multilingual PII
    pool += stream_hf_skip("ai4privacy/pii-masking-300k", None, "train", "source_text", 40000, 20_000_000, 30, 1800)
    # Fresh Japanese Wikipedia
    pool += stream_hf_skip("wikimedia/wikipedia", "20231101.ja", "train", "text", 6000, 8_000_000, 40, 1200)
    # Synthetic hard-negatives + extra PII + needle-in-haystack + structured clean logs
    pool += gen_synthetic(n_clean=20000, n_pii=18000, n_haystack=5000, seed=20261299)
    pool += gen_extra_clean_logs(15000, seed=99991)

    uniq = []
    for d in pool:
        if not d:
            continue
        h = hashlib.sha1(d.encode("utf-8")).digest()
        if h not in seen:
            seen.add(h)
            uniq.append(d)
    rng = random.Random(202612)
    rng.shuffle(uniq)

    tot_chars = sum(len(x) for x in uniq)
    print(f"Fresh unique docs: {len(uniq):,} ({tot_chars/1e6:.2f}M chars, ~{tot_chars/4.0/1e6:.2f}M est tokens)")

    # Split into 2 manageable chunks (~12M tok each) for fast teacher labeling
    mid = len(uniq) // 2
    for fname, chunk in [("train_v2a.txt", uniq[:mid]), ("train_v2b.txt", uniq[mid:])]:
        p = os.path.join(OUT_DIR, fname)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(chunk) + "\n")
        print(f"  wrote {p}: {len(chunk):,} docs ({sum(len(x) for x in chunk)/1e6:.2f}M chars)")


if __name__ == "__main__":
    main()
