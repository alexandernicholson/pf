#!/usr/bin/env python3
"""Phase 2: Build a high-diversity ~15.5M-token multi-domain + multilingual + adversarial
corpus for pf ANE screener distillation, split into deduplicated train_r1 / mine_pool / calib / test."""
import hashlib
import os
import random
import re
from datasets import load_dataset

OUT_DIR = "train/data"
os.makedirs(OUT_DIR, exist_ok=True)


def clean_line(s: str, max_chars: int = 3200) -> str:
    s = s.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    if len(s) > max_chars:
        s = s[:max_chars]
    return s


def stream_hf_texts(repo, name, split, field, target_chars, min_chars=40, max_chars=2400):
    out = []
    got = 0
    try:
        ds = load_dataset(repo, name, split=split, streaming=True)
        for row in ds:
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
    print(f"  loaded {repo} ({name or 'default'}): {len(out)} docs, {got/1e6:.2f}M chars")
    return out


def gen_synthetic(n_clean: int, n_pii: int, n_haystack: int, seed: int = 20261216):
    rng = random.Random(seed)
    first = [
        "Maya", "Jordan", "Liam", "Sofia", "Kenji", "Amina", "Lucas", "Priya", "Elena",
        "Marcus", "Hannah", "Omar", "Chloe", "Devon", "Yuki", "Mateo", "Nadia", "Soren",
        "Mei", "Tariq", "Freya", "Rohan", "Camille", "Hector", "Klara", "Daisuke", "Ananya",
    ]
    last = [
        "Chen", "Patel", "Okafor", "Ramirez", "Tanaka", "Kowalski", "Lindqvist", "Brooks",
        "Nguyen", "Alvarez", "Rossi", "Kim", "Bennett", "Singh", "Dubois", "Morales",
        "Sato", "Takahashi", "Watanabe", "Keller", "Haddad", "Novak", "Moreau", "Silva",
    ]
    ja_names = ["佐藤花子", "田中太郎", "鈴木一郎", "高橋美咲", "伊藤健太", "渡辺直美", "山本翔太", "中村優子"]
    pub_people = [
        "Alan Turing", "Grace Hopper", "Ada Lovelace", "Linus Torvalds", "Marie Curie",
        "Isaac Newton", "Claude Shannon", "Donald Knuth", "Katherine Johnson", "Nikola Tesla",
    ]
    domains = ["gmail.com", "proton.me", "acme-corp.io", "northstar.co", "bluepeak.net", "workmail.org", "outlook.com"]
    pub_urls = [
        "https://docs.python.org/3/library/asyncio.html",
        "https://developer.apple.com/documentation/metal",
        "https://en.wikipedia.org/wiki/B-tree",
        "https://github.com/llvm/llvm-project/releases/tag/llvmorg-19.1.0",
        "https://datatracker.ietf.org/doc/html/rfc9110",
    ]
    streets = [
        "742 Evergreen Terrace", "1280 Market St Suite 400", "55 Bishopsgate",
        "89 Rue de Rivoli", "2104 Pinehurst Ave", "418 Oakridge Blvd Apt 3B",
        "19 Friedrichstrasse", "302 King St W", "1600 Amphitheatre Pkwy",
    ]
    cities = [
        "San Francisco, CA 94107", "Austin, TX 78701", "London EC2N 4BQ",
        "Toronto, ON M5V 2T6", "Seattle, WA 98109", "Berlin 10117", "Chicago, IL 60601",
    ]
    tech_sents = [
        "The consensus engine validates snapshot checksums before advancing the replicated commit log.",
        "Kernel autotuning selected a 32x32 tile layout to keep threadgroup SRAM under 4 KB per simdgroup.",
        "Connection pooling reduced tail latency by 42% under bursty HTTP/1.1 keep-alive workloads.",
        "During release verification, CI executed 4,820 deterministic unit tests across arm64 and x86_64.",
        "Memory bandwidth saturation occurs when arithmetic intensity drops below 28 FLOPs per byte.",
        "The parser emits zero-copy token slices and compacts UTF-8 spans without intermediate allocations.",
        "Benchmark telemetry showed stable p99 latency at 14.3 ms with zero dropped packets.",
        "Compiler pass fusion eliminated redundant quantization barriers between adjacent linear layers.",
    ]
    ja_clean = [
        "本日のシステム監視レポート：全リージョンでエラー率は0.01%未満を維持しています。",
        "データベースのインデックス再構築は予定通り午前3時15分に完了しました。",
        "コンパイラの最適化により、バッチ推論のスループットが2.4倍に向上しました。",
        "次期リリース v4.2.1 では、HTTP/2 ストリーミングと接続プールの改善が含まれます。",
    ]

    def rand_hex(k):
        return "".join(rng.choice("0123456789abcdef") for _ in range(k))

    def rand_alnum(k):
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        return "".join(rng.choice(chars) for _ in range(k))

    def rand_secret():
        kind = rng.randint(0, 6)
        if kind == 0: return f"sk-live-{rand_alnum(24)}"
        if kind == 1: return f"AKIA{''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789') for _ in range(16))}"
        if kind == 2: return f"ghp_{rand_alnum(36)}"
        if kind == 3: return f"xoxb-{rng.randint(100000,999999)}-{rng.randint(100000,999999)}-{rand_alnum(24)}"
        if kind == 4: return f"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.{rand_alnum(32)}.{rand_alnum(28)}"
        if kind == 5: return f"postgres://admin:{rand_alnum(16)}@db.internal.prod:5432/billing"
        return f"Bearer {rand_alnum(40)}"

    docs = []

    # 1. Hard-negative clean documents (dates, versions, public URLs, public figures, UUIDs, hashes, code, JSON)
    for i in range(n_clean):
        mode = i % 7
        if mode == 0:
            docs.append(
                f"[{2020+i%6}-{1+i%12:02d}-{1+i%28:02d}T{i%24:02d}:{i%60:02d}:00Z] INFO worker-{(i%16)+1} "
                f"req_id={rand_hex(8)}-{rand_hex(4)}-4{rand_hex(3)}-a{rand_hex(3)}-{rand_hex(12)} "
                f"commit={rand_hex(40)} status=200 latency_ms={rng.randint(1,450)} bytes={rng.randint(128,99999)}"
            )
        elif mode == 1:
            docs.append(
                f"Release v{rng.randint(1,9)}.{rng.randint(0,25)}.{rng.randint(0,99)} published on "
                f"{2021+i%5}-{1+i%12:02d}-{1+i%28:02d}. See {rng.choice(pub_urls)} for migration guide. "
                f"{rng.choice(tech_sents)} {rng.choice(tech_sents)}"
            )
        elif mode == 2:
            docs.append(
                f"In computer science history, {rng.choice(pub_people)} pioneered foundational ideas discussed in "
                f"chapter {rng.randint(1,20)}. {rng.choice(tech_sents)} {rng.choice(tech_sents)}"
            )
        elif mode == 3:
            docs.append(
                f'{{"service":"indexer","version":"3.{i%9}.{i%50}","host":"10.0.{i%255}.{1+i%250}",'
                f'"sha256":"{rand_hex(64)}","rows":{rng.randint(10,50000)},"ok":true}}'
            )
        elif mode == 4:
            docs.append(
                f"def compute_crc32(buf: bytes, seed: int = 0x{rand_hex(8)}) -> int: "
                f"# ref {rng.choice(pub_urls)} ; return (len(buf) * 2654435761 ^ seed) & 0xFFFFFFFF"
            )
        elif mode == 5:
            docs.append(" ".join(rng.choice(ja_clean) for _ in range(rng.randint(2, 4))))
        else:
            docs.append(" ".join(rng.choice(tech_sents) for _ in range(rng.randint(2, 6))))

    # 2. High-diversity PII documents across ALL 8 categories + multilingual + tricky formats
    for i in range(n_pii):
        fn, ln = rng.choice(first), rng.choice(last)
        em = f"{fn.lower()}.{ln.lower()}{rng.randint(1,999)}@{rng.choice(domains)}"
        ph = rng.choice([
            f"+1 ({rng.randint(200,989)}) 555-{rng.randint(1000,9999)}",
            f"{rng.randint(200,989)}-{rng.randint(200,999)}-{rng.randint(1000,9999)}",
            f"+44 20 7946 {rng.randint(1000,9999)}",
            f"090-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}",
        ])
        dob = f"{rng.randint(1955,2004)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        acct = rng.choice([
            f"{rng.randint(4000,4999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}",
            f"ACCT-{rng.randint(10000000,99999999)}",
            f"DE89 3704 0044 0532 {rng.randint(1000,9999)} {rng.randint(10,99)}",
            f"{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}",
        ])
        addr = f"{rng.choice(streets)}, {rng.choice(cities)}"
        priv_url = f"https://portal.{rng.choice(domains)}/users/{fn.lower()}_{ln.lower()}/invoice?token={rand_alnum(12)}"
        sec = rand_secret()
        kind = i % 10
        if kind == 0:  # Single-item secret in code/config
            docs.append(f'export API_KEY="{sec}" # service config for staging')
        elif kind == 1:  # Single-item bare email / phone / acct
            docs.append(rng.choice([
                f"reply to {em}", f"call {ph} ASAP", f"wire to account {acct}", f"ship to {addr}",
                f"DOB: {dob}", f"private link: {priv_url}", f"owner: {fn} {ln}",
            ]))
        elif kind == 2:  # Support ticket with mixed categories
            docs.append(
                f"Ticket #{10000+i}: {fn} {ln} (DOB {dob}) requested address update to {addr}. "
                f"Contact {em} or {ph}. Billing account {acct}. {rng.choice(tech_sents)}"
            )
        elif kind == 3:  # Minified JSON log with single PII field
            field = rng.choice([
                f'"email":"{em}"', f'"phone":"{ph}"', f'"token":"{sec}"',
                f'"customer":"{fn} {ln}"', f'"card":"{acct}"', f'"address":"{addr}"',
                f'"callback":"{priv_url}"', f'"birth_date":"{dob}"',
            ])
            docs.append(f'{{"ts":"2026-04-12T08:11:22Z","lvl":"INFO","req":{i},{field},"ok":true}}')
        elif kind == 4:  # Japanese PII
            jn = rng.choice(ja_names)
            docs.append(
                f"担当者：{jn}（電話 090-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}、"
                f"メール {em}）住所：東京都渋谷区道玄坂{rng.randint(1,30)}-{rng.randint(1,20)}-"
                f"{rng.randint(1,15)} 口座番号 {rng.randint(1000000,9999999)} 生年月日 {dob}"
            )
        elif kind == 5:  # Auth log with secret + URL
            docs.append(
                f"[2026-05-01T14:22:10Z] WARN auth-proxy caller={fn} {ln} auth={sec} "
                f"redirect={priv_url} status=401"
            )
        elif kind == 6:  # Prose with subtle single person name or DOB
            docs.append(
                f"{rng.choice(tech_sents)} Please verify that {fn} {ln} signed off on the deployment "
                f"before {dob}. {rng.choice(tech_sents)}"
            )
        elif kind == 7:  # Obfuscated / spaced contact
            docs.append(
                f"Reach out via {fn.lower()}.{ln.lower()} [at] {rng.choice(domains)} or mobile {ph}; "
                f"backup key {sec}."
            )
        elif kind == 8:  # CSV row
            docs.append(f"{i},{fn} {ln},{em},{ph},{dob},{acct},\"{addr}\"")
        else:  # Emoji + mixed markdown
            docs.append(
                f"🚀 Alert: **{fn} {ln}** <{em}> updated webhook `{priv_url}` using `{sec}`. "
                f"{rng.choice(tech_sents)}"
            )

    # 3. Needle-in-a-haystack long docs (1 single PII item buried in ~400-800 tokens of clean prose!)
    for i in range(n_haystack):
        fn, ln = rng.choice(first), rng.choice(last)
        em = f"{fn.lower()}.{ln.lower()}{rng.randint(1,99)}@{rng.choice(domains)}"
        ph = f"+1-{rng.randint(200,989)}-555-{rng.randint(1000,9999)}"
        sec = rand_secret()
        acct = f"{rng.randint(4000,4999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
        addr = f"{rng.choice(streets)}, {rng.choice(cities)}"
        needle = rng.choice([
            f"Contact {em} for access.",
            f"Emergency line: {ph}.",
            f"Temporary key: {sec}.",
            f"Reimbursement card: {acct}.",
            f"Mailing address: {addr}.",
            f"Approved by {fn} {ln} (DOB 1988-07-19).",
        ])
        n_sents = rng.randint(14, 28)
        sents = [rng.choice(tech_sents) for _ in range(n_sents)]
        pos = rng.randint(0, n_sents)
        sents.insert(pos, needle)
        docs.append(" ".join(sents))

    return docs


def main():
    print("Streaming public HuggingFace corpora (~42M chars)...")
    pool = []
    # ~18M chars clean web/educational prose (~4.2M tok)
    pool += stream_hf_texts("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 18_000_000, 60, 2200)
    # ~14M chars open multilingual PII dataset (~3.5M tok)
    pool += stream_hf_texts("ai4privacy/pii-masking-300k", None, "train", "source_text", 14_000_000, 30, 1800)
    # ~6M chars Japanese Wikipedia (~2.0M tok)
    pool += stream_hf_texts("wikimedia/wikipedia", "20231101.ja", "train", "text", 6_000_000, 40, 1200)
    # ~6M chars Python code (~1.8M tok)
    pool += stream_hf_texts("iamtarun/python_code_instructions_18k_alpaca", None, "train", "output", 6_000_000, 40, 1800)

    print("Generating targeted hard-negative, PII, and needle-in-haystack synthetic docs...")
    synth = gen_synthetic(n_clean=16000, n_pii=16000, n_haystack=4000)
    print(f"  synthetic: {len(synth)} docs, {sum(len(x) for x in synth)/1e6:.2f}M chars")
    pool += synth

    # Strict SHA1 deduplication + deterministic shuffle
    seen = set()
    uniq = []
    for d in pool:
        if not d:
            continue
        h = hashlib.sha1(d.encode("utf-8")).digest()
        if h not in seen:
            seen.add(h)
            uniq.append(d)
    rng = random.Random(42)
    rng.shuffle(uniq)

    total_chars = sum(len(x) for x in uniq)
    print(f"Total unique docs: {len(uniq)} ({total_chars/1e6:.2f}M chars, ~{total_chars/4.0/1e6:.2f}M est tokens)")

    # Split: 66% train_r1, 18% mine_pool, 8% calib, 8% test
    n = len(uniq)
    i1 = int(n * 0.66)
    i2 = int(n * 0.84)
    i3 = int(n * 0.92)
    splits = {
        "train_r1.txt":  uniq[:i1],
        "mine_pool.txt": uniq[i1:i2],
        "calib.txt":     uniq[i2:i3],
        "test.txt":      uniq[i3:],
    }
    for fname, docs in splits.items():
        p = os.path.join(OUT_DIR, fname)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(docs) + "\n")
        print(f"  wrote {p}: {len(docs)} docs, {sum(len(x) for x in docs)/1e6:.2f}M chars")


if __name__ == "__main__":
    main()
