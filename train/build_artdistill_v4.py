#!/usr/bin/env python3
"""True Trace-Driven ArtDistill v4 Generator:
1. Generates 36,000 targeted counterfactual pairs specifically attacking v3.5's measured bottlenecks:
   - secret (74.55% F1 -> real API keys, JWTs, DB URLs, .env, SSH/PEM vs git SHAs, Docker digests, UUIDs, placeholders)
   - private_person (87.18% F1 -> global names, initials, CJK/accented names vs public/brand/algorithm/code names)
   - private_address (87.79% F1 -> multi-clause US/UK/EU/JP street+unit+ZIP vs city/state/office region names)
   - account_number / phone / email / date / url in dense multi-entity tickets, logs, JSON, Slack, and code!
2. Teacher-labels all 36,000 docs via `./pf --no-screen --dump-teacher` (~20s on Metal+SME2).
   Strictly never touches mine_pool.bin / calib.bin / test.bin!
"""
import os
import random
import string
import subprocess
import time

OUT_TXT = "train/data/artdistill_v4.txt"
OUT_BIN = "train/data/artdistill_v4.bin"

FIRST_NAMES = [
    "Maya", "Elena", "Aarav", "Kenji", "Sofia", "Mateo", "Priya", "Liam", "Nadia", "Tariq",
    "Hiroshi", "Chloe", "Soren", "Amara", "Viktor", "Yuki", "Fatima", "Lucas", "Mei", "Daniel",
    "Camila", "Rohan", "Ingrid", "Omar", "Hannah", "Takeshi", "Zara", "Dmitri", "Isabella", "Kofi",
    "Freya", "Andres", "Ananya", "Sebastian", "Leila", "Min-Jun", "Chiara", "Bram", "Noor", "Gideon",
]
LAST_NAMES = [
    "Chen", "Rostova", "Patel", "Takahashi", "Morales", "Kowalski", "Okafor", "Lindqvist", "Al-Mansoor",
    "Yamamoto", "Desai", "Petrov", "Nakamura", "Hernandez", "Vandenberg", "Bhattacharya", "Sorensen",
    "Keller", "Diallo", "Benitez", "Sato", "Novak", "Ferreira", "Haddad", "Kim", "O'Connor",
    "MacLeod", "De Vries", "Moreau", "Rossi", "Silva", "Tanaka", "Chatterjee", "Bergstrom", "Adebayo",
]
MIDDLE_INITS = ["A.", "M.", "K.", "R.", "J.", "L.", "S.", "E.", "T.", "W."]
TITLES = ["Dr.", "Prof.", "Mr.", "Ms.", "Mrs.", "Atty."]

CJK_NAMES = [
    "佐藤健太", "鈴木美咲", "高橋翔太", "田中結衣", "渡辺大輔", "伊藤さくら", "山本直樹", "中村陽菜",
    "小林蓮", "加藤愛", "吉田拓海", "山田凛", "佐々木翼", "山口葵", "松本陸", "井上優奈",
    "王伟", "李娜", "张敏", "刘洋", "陈静", "杨帆", "赵磊", "黄婷",
]
CJK_ADDRS = [
    "東京都渋谷区神南1-19-11 パークウェースクエア2階",
    "大阪府大阪市北区梅田2-4-9 ブリーゼタワー15F",
    "神奈川県横浜市中区みなとみらい3-5-1 マンション402号室",
    "京都府京都市中京区河原町通三条下ル大黒町58",
    "北海道札幌市中央区北5条西2-5 JRタワー801",
    "福岡県福岡市中央区天神2-11-1 福岡パルコ7F",
]

STREETS = [
    "NW Flanders St", "Oakwood Ave", "Maple Ridge Rd", "S Market St", "Cedar Lane",
    "Bishopsgate", "Rue de Rivoli", "Friedrichstraße", "W 42nd St", "Peachtree Blvd",
    "Harborview Dr", "Elmhurst Ct", "Sycamore Pkwy", "Kensington High St", "Avenida Reforma",
]
CITIES = [
    ("Portland", "OR", "97209"), ("Austin", "TX", "78701"), ("Seattle", "WA", "98104"),
    ("Chicago", "IL", "60611"), ("Boston", "MA", "02116"), ("Denver", "CO", "80202"),
    ("San Jose", "CA", "95113"), ("Atlanta", "GA", "30308"), ("London", "UK", "SW1A 2AA"),
    ("Toronto", "ON", "M5V 2T6"), ("Berlin", "DE", "10117"), ("Paris", "FR", "75004"),
    ("Dublin", "IE", "D02 X285"), ("Sydney", "NSW", "2000"), ("Brooklyn", "NY", "11201"),
]
DOMAINS = [
    "gmail.com", "proton.me", "fastmail.com", "outlook.com", "northstar.io",
    "acme-corp.co.uk", "veridian.org", "cloudops.dev", "example.net", "mailbox.jp",
]

# Clean lookalike public/tech/brand names & regions (NOT private PII!)
PUBLIC_NAMES = [
    "Alan Turing", "Ada Lovelace", "Isaac Newton", "Marie Curie", "Albert Einstein",
    "Grace Hopper", "Claude Shannon", "Edsger Dijkstra", "Donald Knuth", "Linus Torvalds",
    "Nikola Tesla", "Joseph Fourier", "Carl Gauss", "Leonhard Euler", "Bayes",
    "Morgan Stanley", "Goldman Sachs", "Johnson & Johnson", "Procter & Gamble", "Ford Motor",
    "Alice", "Bob", "Charlie", "Eve",
]
CLEAN_LOCS = [
    "us-east-1", "eu-west-2", "ap-northeast-1", "San Francisco", "Tokyo", "London",
    "European Union", "North America", "California", "New York City", "Silicon Valley",
    "Wall Street", "Broadway", "Pacific Northwest",
]
CLEAN_PROJECTS = [
    "llama-3.3", "openssl-3.4.0", "postgres-17", "pytorch-2.7", "metal-shader-v4",
    "redis-7.4", "kafka-3.9", "nginx-1.27", "envoy-proxy", "coreml-runtime",
]


def rand_alnum(rng, n):
    chars = string.ascii_letters + string.digits
    return "".join(rng.choice(chars) for _ in range(n))


def rand_hex(rng, n):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def rand_b64(rng, n):
    chars = string.ascii_letters + string.digits + "+/_-"
    return "".join(rng.choice(chars) for _ in range(n))


def gen_secret(rng):
    k = rng.randrange(12)
    if k == 0: return f"sk-proj-{rand_alnum(rng, 40)}"
    if k == 1: return f"sk-live-{rand_alnum(rng, 32)}"
    if k == 2: return f"sk-ant-api03-{rand_b64(rng, 44)}"
    if k == 3: return f"ghp_{rand_alnum(rng, 36)}"
    if k == 4: return f"AKIA{''.join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16))}"
    if k == 5: return f"xoxb-{rng.randint(100000000,999999999)}-{rng.randint(100000000,999999999)}-{rand_alnum(rng, 24)}"
    if k == 6: return f"AIzaSy{rand_b64(rng, 33)}"
    if k == 7: return f"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.{rand_b64(rng, 36)}.{rand_b64(rng, 32)}"
    if k == 8: return f"whsec_{rand_alnum(rng, 32)}"
    if k == 9: return f"postgres://admin:{rand_alnum(rng, 18)}@db-prod.internal:5432/billing"
    if k == 10: return f"rk_live_{rand_alnum(rng, 28)}"
    return f"{rand_alnum(rng, 8)}!{rand_alnum(rng, 6)}#{rng.randint(10,99)}"


def gen_clean_hash_or_id(rng):
    k = rng.randrange(9)
    if k == 0: return f"commit {rand_hex(rng, 40)}"
    if k == 1: return f"sha256:{rand_hex(rng, 64)}"
    if k == 2: return f"trace_id={rand_hex(rng, 8)}-{rand_hex(rng, 4)}-4{rand_hex(rng, 3)}-a{rand_hex(rng, 3)}-{rand_hex(rng, 12)}"
    if k == 3: return f"etag=\"W/{rand_hex(rng, 16)}\""
    if k == 4: return f"integrity=\"sha512-{rand_b64(rng, 44)}==\""
    if k == 5: return f"build_id=v{rng.randint(1,9)}.{rng.randint(0,20)}.{rng.randint(0,99)}+{rand_hex(rng, 8)}"
    if k == 6: return "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    if k == 7: return "<YOUR_OPENAI_API_KEY>"
    return f"0x{rand_hex(rng, 16)}"


def gen_person(rng):
    k = rng.randrange(6)
    if k == 0:
        return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    if k == 1:
        return f"{rng.choice(TITLES)} {rng.choice(FIRST_NAMES)} {rng.choice(MIDDLE_INITS)} {rng.choice(LAST_NAMES)}"
    if k == 2:
        return f"{rng.choice(FIRST_NAMES)} {rng.choice(MIDDLE_INITS)} {rng.choice(LAST_NAMES)}"
    if k == 3:
        return f"{rng.choice(LAST_NAMES)}, {rng.choice(FIRST_NAMES)}"
    if k == 4:
        return rng.choice(CJK_NAMES)
    return f"{rng.choice(MIDDLE_INITS)} {rng.choice(LAST_NAMES)}"


def gen_address(rng):
    k = rng.randrange(5)
    if k == 4:
        return rng.choice(CJK_ADDRS)
    num = rng.randint(10, 9999)
    st = rng.choice(STREETS)
    city, state, z = rng.choice(CITIES)
    unit = rng.choice(["", f", Apt {rng.randint(1,45)}B", f", Suite {rng.randint(100,900)}", f" #{rng.randint(1,20)}"])
    if k == 0:
        return f"{num} {st}{unit}, {city}, {state} {z}"
    if k == 1:
        return f"{num} {st}, {city} {z}"
    if k == 2:
        return f"PO Box {rng.randint(100,9999)}, {city}, {state} {z}"
    return f"{num} {st}{unit}"


def gen_phone(rng):
    k = rng.randrange(5)
    a, b, c = rng.randint(201, 989), rng.randint(200, 999), rng.randint(1000, 9999)
    if k == 0: return f"+1 ({a}) {b}-{c}"
    if k == 1: return f"{a}-{b}-{c}"
    if k == 2: return f"+44 20 7{rng.randint(100,999)} {rng.randint(1000,9999)}"
    if k == 3: return f"090-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
    return f"({a}) {b}.{c}"


def gen_email(rng, name=None):
    fn = rng.choice(FIRST_NAMES).lower().replace("-", "")
    ln = rng.choice(LAST_NAMES).lower().replace("'", "").replace(" ", "")
    sep = rng.choice([".", "_", ""])
    suf = rng.choice(["", str(rng.randint(1, 99))])
    return f"{fn}{sep}{ln}{suf}@{rng.choice(DOMAINS)}"


def gen_acct(rng):
    k = rng.randrange(5)
    if k == 0: return f"{rng.randint(4000,4999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
    if k == 1: return f"{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
    if k == 2: return f"ACCT-{rng.randint(10000000,99999999)}"
    if k == 3: return f"GB29NWBK{rng.randint(10000000000000,99999999999999)}"
    return f"{rng.randint(1000000000,9999999999)}"


def gen_dob(rng):
    y = rng.randint(1950, 2005)
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
    k = rng.randrange(4)
    if k == 0: return f"{m:02d}/{d:02d}/{y}"
    if k == 1: return f"{y}-{m:02d}-{d:02d}"
    if k == 2: return f"{months[m-1]} {d}, {y}"
    return f"{d} {months[m-1][:3]} {y}"


def gen_url(rng):
    u = rng.choice(FIRST_NAMES).lower() + str(rng.randint(10, 999))
    k = rng.randrange(4)
    if k == 0: return f"https://linkedin.com/in/{u}-{rng.choice(LAST_NAMES).lower()}"
    if k == 1: return f"https://docs.google.com/document/d/{rand_alnum(rng, 24)}/edit"
    if k == 2: return f"https://portal.northstar.io/users/{u}/invoices/{rng.randint(1000,9999)}"
    return f"https://github.com/{u}/private-dotfiles"


def build_docs(n_total: int = 36000):
    rng = random.Random(20261217)
    docs = []

    # 1. Secret-focused positives (7,500 docs) — v3.5's #1 accuracy opportunity!
    sec_templates = [
        'export OPENAI_API_KEY="{sec}" && python run.py',
        'Authorization: Bearer {sec}',
        'curl -H "x-api-key: {sec}" https://api.example.com/v1/messages',
        '{{"env":"prod","stripe_key":"{sec}","webhook_secret":"{sec2}"}}',
        'DEBUG auth: failed login for user {email} with password={sec}',
        'AWS_ACCESS_KEY_ID={sec} AWS_SECRET_ACCESS_KEY={sec2} aws s3 ls',
        'Please rotate the staging token {sec} before 5pm, thanks {name}.',
        'DATABASE_URL={sec} # do not commit to git',
        'Slack bot token is {sec} and signing secret is {sec2}.',
        'config.yaml: api_token: {sec} | owner: {name} ({email})',
        'Use basic auth credential {sec} to pull the private registry.',
        'Incident #4092: leaked credential {sec} found in CI logs by {name}.',
        'Header X-Webhook-Token: {sec} failed HMAC check for account {acct}.',
        'Temp password for {name} is {sec}; please reset after sign-in.',
    ]
    for _ in range(7500):
        docs.append(rng.choice(sec_templates).format(
            sec=gen_secret(rng), sec2=gen_secret(rng),
            name=gen_person(rng), email=gen_email(rng), acct=gen_acct(rng),
        ))

    # 2. Hard Clean Lookalikes for secrets/names/addresses (7,500 docs) — kills FPs!
    clean_templates = [
        'Merged {ch} into main branch for {proj}; all 142 unit tests passed in {loc}.',
        'Docker image digest {ch} deployed to {loc} cluster with latency p99=4.2ms.',
        'Set OPENAI_API_KEY={ph} in your local .env file before running {proj}.',
        'In {proj}, the {pub} algorithm reduces time complexity from O(n^2) to O(n log n).',
        'Benchmark report ({pub} et al., 2024): throughput improved 3.4x on {loc} instances.',
        'Request failed with {ch}; retry backoff configured to 250ms in {proj}.',
        'Suppose {pub} sends an encrypted message to {pub2} over an untrusted channel.',
        'Office expansion: engineering hubs in {loc} and {loc2} are hiring compiler engineers.',
        'The {pub} transform and {proj} kernel achieve 98.4% hardware utilization.',
        'Log: [2026-06-14T12:00:00Z] INFO healthcheck status=200 {ch} region={loc}',
        'Documentation example: pass header Authorization: Bearer <API_TOKEN> to /v1/models.',
        'Checksum verified: {ch} matches upstream release tarball for {proj}.',
        'Comparing {pub} vs {pub2} quarterly earnings growth across {loc} markets.',
        'Compiler flag -mcpu=native enabled vectorization; hash={ch} size=4096 bytes.',
    ]
    for _ in range(7500):
        docs.append(rng.choice(clean_templates).format(
            ch=gen_clean_hash_or_id(rng),
            ph=rng.choice(["your-api-key-here", "sk-xxxxxxxxxxxx", "$OPENAI_API_KEY", "<REDACTED>"]),
            proj=rng.choice(CLEAN_PROJECTS),
            pub=rng.choice(PUBLIC_NAMES),
            pub2=rng.choice(PUBLIC_NAMES),
            loc=rng.choice(CLEAN_LOCS),
            loc2=rng.choice(CLEAN_LOCS),
        ))

    # 3. Multi-clause Addresses + Person Names (9,000 docs) — attacks 2-hop span boundaries!
    addr_person_templates = [
        'Ship order #{oid} to {name} at {addr}. Delivery phone: {phone}.',
        'Patient {name} (DOB: {dob}) resides at {addr}; emergency contact {name2} ({phone}).',
        'Billing statement for {name}: {addr} | Account #{acct} | Email: {email}.',
        '{{"customer":"{name}","shipping_address":"{addr}","billing_address":"{addr2}"}}',
        'Dear {name}, please confirm your home address ({addr}) and phone ({phone}).',
        '担当者：{cjk_name}（住所：{cjk_addr}、電話：{phone}、メール：{email}）',
        'Legal notice served to {name} c/o {name2}, {addr}. Reference: {acct}.',
        'From: {name} <{email}> | To: {name2} <{email2}> | Re: Lease at {addr}',
        'Candidate {name} applied from {addr}; portfolio {url} and mobile {phone}.',
        'Update KYC record: name={name}, dob={dob}, address="{addr}", id={acct}.',
        'Hi {name}, I left the spare keys with {name2} at {addr} before heading to {loc}.',
        'Receipt for {name}: card ending {acct}, mailed to {addr}, digital copy to {email}.',
    ]
    for _ in range(9000):
        docs.append(rng.choice(addr_person_templates).format(
            oid=rng.randint(10000, 999999),
            name=gen_person(rng), name2=gen_person(rng),
            cjk_name=rng.choice(CJK_NAMES), cjk_addr=rng.choice(CJK_ADDRS),
            addr=gen_address(rng), addr2=gen_address(rng),
            phone=gen_phone(rng), email=gen_email(rng), email2=gen_email(rng),
            dob=gen_dob(rng), acct=gen_acct(rng), url=gen_url(rng),
            loc=rng.choice(CLEAN_LOCS),
        ))

    # 4. Dense Multi-Entity Compositional Enterprise Logs / Tickets / Chat (12,000 docs)
    dense_templates = [
        'Ticket #{oid}: {name} ({email}, {phone}) reported unauthorized charge on {acct}. DOB {dob}, address {addr}. Token {sec}.',
        '{{"messages":[{{"role":"user","content":"Hi, I am {name} born {dob}. My account {acct} has an issue. Call {phone} or email {email}."}}]}}',
        '[ERROR] webhook failed user={name} email={email} url={url} secret={sec} trace={ch}',
        'Support chat: "{name}: Can you update my shipping address to {addr}? Also my new number is {phone} and profile is {url}."',
        'HR onboarding: employee={name}, start_dob={dob}, bank_acct={acct}, home="{addr}", personal_email={email}, manager={name2}.',
        'Incident summary by {name}: {proj} pod in {loc} exposed {sec} and customer record ({name2}, {email}, {phone}, {acct}).',
        'Refund request: {name} | Card/Acct: {acct} | Phone: {phone} | Address: {addr} | Receipt URL: {url}',
        'Meeting notes ({pub} architecture review): attendees {name} ({email}) and {name2} ({phone}); staging key {sec}; commit {ch}.',
        'Forwarding from {name} <{email}>: Please send tax form for SSN/Acct {acct} (DOB {dob}) to {addr}.',
        'API debug dump: auth="Bearer {sec}" caller="{name}" callback="{url}" phone="{phone}" region="{loc}"',
        'Quick check: does {name} still live at {addr}? Their email {email} bounced, try {phone} or {url}.',
        'Invoice #{oid} billed to {name}, {addr}. Direct debit {acct}. Questions? Contact {name2} at {email} or {phone}.',
    ]
    for _ in range(12000):
        docs.append(rng.choice(dense_templates).format(
            oid=rng.randint(1000, 999999),
            name=gen_person(rng), name2=gen_person(rng),
            email=gen_email(rng), phone=gen_phone(rng),
            acct=gen_acct(rng), dob=gen_dob(rng),
            addr=gen_address(rng), sec=gen_secret(rng),
            url=gen_url(rng), ch=gen_clean_hash_or_id(rng),
            proj=rng.choice(CLEAN_PROJECTS), loc=rng.choice(CLEAN_LOCS),
            pub=rng.choice(PUBLIC_NAMES),
        ))

    rng.shuffle(docs)
    return docs[:n_total]


def main():
    os.makedirs("train/data", exist_ok=True)
    docs = build_docs(36000)
    with open(OUT_TXT, "w") as f:
        for d in docs:
            f.write(d.replace("\n", " ") + "\n")
    print(f"Wrote {len(docs):,} ArtDistill v4 docs to {OUT_TXT}")
    t0 = time.time()
    subprocess.run(
        ["./pf", "--no-screen", "--lines", "--stats", "--dump-teacher", OUT_BIN, "-f", OUT_TXT],
        check=True,
    )
    print(f"Teacher-labeled {OUT_BIN} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
