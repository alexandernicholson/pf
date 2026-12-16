#!/usr/bin/env python3
"""ArtDistill (inspired by facebookresearch/ArtRL, arXiv:2612.21970):
Generates ~25,000 targeted minimal counterfactual pairs & hard edge-case rewrites directly
attacking v3's exact failure boundaries (public vs private names, secrets vs checksums/SHAs,
code/SQL/config identifiers, partial addresses/dates, multilingual & obfuscated PII),
then verifies every single document blindly via the frozen 1.5B Metal+SME2 teacher."""
import os
import random
import subprocess
import time

OUT_TXT = "train/data/artdistill_v35.txt"
OUT_BIN = "train/data/artdistill_v35.bin"

PUBLIC_PEOPLE = [
    "Alan Turing", "Marie Curie", "Barack Obama", "Ada Lovelace", "Albert Einstein",
    "Grace Hopper", "Linus Torvalds", "Donald Knuth", "Jane Austen", "Nikola Tesla",
    "Isaac Newton", "Charles Darwin", "Katherine Johnson", "Richard Feynman", "Claude Shannon",
    "Tim Berners-Lee", "Ken Thompson", "Dennis Ritchie", "Guido van Rossum", "Bjarne Stroustrup",
    "Hayao Miyazaki", "Haruki Murakami", "Akira Kurosawa", "Satoshi Nakamoto", "Yann LeCun",
    "Geoffrey Hinton", "Yoshua Bengio", "Fei-Fei Li", "Andrej Karpathy", "Ilya Sutskever",
    "Taylor Swift", "LeBron James", "Serena Williams", "Shohei Ohtani", "Lionel Messi",
    "Abraham Lincoln", "George Washington", "Winston Churchill", "Nelson Mandela", "Mahatma Gandhi",
    "Angela Merkel", "Emmanuel Macron", "Fumio Kishida", "Shinzo Abe", "Napoleon Bonaparte",
    "William Shakespeare", "Leo Tolstoy", "Fyodor Dostoevsky", "Gabriel Garcia Marquez", "Franz Kafka",
    "Wolfgang Amadeus Mozart", "Ludwig van Beethoven", "Johann Sebastian Bach", "Pablo Picasso", "Vincent van Gogh",
    "Leonardo da Vinci", "Michelangelo", "Frida Kahlo", "Andy Warhol", "Banksy",
    "Sherlock Holmes", "Harry Potter", "Luke Skywalker", "Frodo Baggins", "Elizabeth Bennet",
    "Jay Gatsby", "Atticus Finch", "Hermione Granger", "Bruce Wayne", "Tony Stark",
    "John von Neumann", "Kurt Godel", "Emmy Noether", "Srinivasa Ramanujan", "Terence Tao",
    "Barbara Liskov", "Leslie Lamport", "Edsger Dijkstra", "Margaret Hamilton", "Vint Cerf",
    "Bob Kahn", "Whitfield Diffie", "Martin Hellman", "Adi Shamir", "Ron Rivest",
    "Satya Nadella", "Tim Cook", "Jensen Huang", "Lisa Su", "Sundar Pichai",
    "Steve Jobs", "Bill Gates", "Jeff Bezos", "Warren Buffett", "Charlie Munger",
    "Marie Antoinette", "Julius Caesar", "Cleopatra", "Alexander the Great", "Genghis Khan",
    "Oda Nobunaga", "Tokugawa Ieyasu", "Miyamoto Musashi", "Murasaki Shikibu", "Natsume Soseki",
    "Sigmund Freud", "Carl Jung", "Karl Marx", "Adam Smith", "John Maynard Keynes",
    "Milton Friedman", "Noam Chomsky", "Judith Butler", "Hannah Arendt", "Simone de Beauvoir",
]

PRIVATE_FIRST = [
    "Maya", "Kenji", "Priya", "Mateo", "Sofia", "Liam", "Aisha", "Hiroshi", "Elena", "Darius",
    "Nadia", "Tomasz", "Mei", "Chidi", "Fatima", "Lukas", "Hana", "Rafael", "Zainab", "Oskar",
    "Ananya", "Gabriel", "Yuki", "Soren", "Camila", "Ibrahim", "Katarina", "Min-jun", "Beatriz", "Tariq",
    "Rachel", "Devon", "Keiko", "Mateusz", "Amara", "Henrik", "Leila", "Caleb", "Nora", "Samir",
    "Tessa", "Arjun", "Freya", "Diego", "Yuna", "Malik", "Ingrid", "Owen", "Rina", "Farah",
]

PRIVATE_LAST = [
    "Chen", "Patel", "Alvarez", "Sato", "Okafor", "Kowalski", "Lindqvist", "Haddad", "Nakamura", "Reyes",
    "Bhattacharya", "Novak", "Gomez", "Mensah", "Takahashi", "Vargas", "Petrov", "Kim", "Silva", "Al-Mansoor",
    "Morales", "Johansson", "Nguyen", "Diallo", "Watanabe", "Delgado", "Popov", "Park", "Costa", "Farouk",
    "Bernstein", "MacLeod", "Yamamoto", "Szabo", "Adeyemi", "Nystrom", "Khoury", "Gallagher", "Fujimoto", "Aziz",
]

ORGS_WITH_NAMES = [
    "Washington Post", "Lincoln Financial", "Goldman Sachs", "Morgan Stanley", "JPMorgan Chase",
    "Johnson & Johnson", "Procter & Gamble", "Ford Motor Company", "Disney Studios", "Warner Bros",
    "Stanford University", "Harvard Medical School", "Johns Hopkins Hospital", "University of Tokyo",
    "Mayo Clinic", "Bell Labs", "Hewlett-Packard", "McKinsey & Company", "Ernst & Young", "Deloitte",
    "Taylor & Francis", "John Wiley & Sons", "Addison-Wesley", "O'Reilly Media", "Springer Nature",
    "Mercedes-Benz", "Rolls-Royce", "Louis Vuitton", "Ralph Lauren", "Calvin Klein",
]

CODE_IDENTIFIERS = [
    "JohnDoeFixture", "user_alice_test", "class PersonName", "struct CustomerAddress", "author_name",
    "mock_email_addr", "FAKE_API_KEY", "TEST_SECRET_TOKEN", "example_phone_num", "dummy_ssn_value",
    "parse_date_iso", "format_phone_e164", "validate_iban", "scrub_pii_tokens", "redacted_user_id",
    "UserProfileDTO", "BillingAccountRepo", "OAuthTokenService", "JwtSignatureVerifier", "EnvSecretLoader",
]

CLEAN_NON_SECRETS = [
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3",
    "550e8400-e29b-41d4-a716-446655440000",
    "00000000-0000-0000-0000-000000000000",
    "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "YOUR_API_KEY_HERE", "REPLACE_WITH_SECRET", "sk-xxxxxxxxxxxxxxxxxxxxxxxx",
    "ghp_exampletokenplaceholder0000000000", "AKIAIOSFODNN7EXAMPLE",
    "v2.14.3-rc1", "RFC-9110", "ISO-8601", "UTF-8", "#FF5733", "0xDEADBEEF",
    "commit 48a00e2c9f1a7b3d", "docker.io/library/postgres:16.4-alpine",
    "https://docs.python.org/3/library/hashlib.html", "https://github.com/openai/privacy-filter",
    "127.0.0.1:8080", "192.168.1.1", "10.0.0.1", "2026-12-17T00:00:00Z",
]

STREETS = [
    "Oak St", "Maple Ave", "Cedar Ln", "Washington Blvd", "Lincoln Way", "Park Rd",
    "Elm St", "Highland Dr", "Sunset Blvd", "River Rd", "Pine Ct", "Lakeview Ter",
]
CITIES = [
    ("Austin", "TX", "78701"), ("Seattle", "WA", "98104"), ("Denver", "CO", "80202"),
    ("Chicago", "IL", "60611"), ("Boston", "MA", "02116"), ("Portland", "OR", "97205"),
    ("San Jose", "CA", "95113"), ("Atlanta", "GA", "30309"), ("Miami", "FL", "33131"),
]

ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
HEX = "0123456789abcdef"


def rand_str(rng, alphabet, n):
    return "".join(rng.choice(alphabet) for _ in range(n))


def gen_real_secret(rng):
    kind = rng.randint(0, 9)
    if kind == 0: return "sk-proj-" + rand_str(rng, ALNUM + "_-", 40)
    if kind == 1: return "sk-live-" + rand_str(rng, ALNUM, 32)
    if kind == 2: return "ghp_" + rand_str(rng, ALNUM, 36)
    if kind == 3: return "AKIA" + rand_str(rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", 16)
    if kind == 4: return "AIzaSy" + rand_str(rng, ALNUM + "_-", 33)
    if kind == 5: return "xoxb-" + rand_str(rng, "0123456789", 11) + "-" + rand_str(rng, ALNUM, 24)
    if kind == 6: return "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9." + rand_str(rng, ALNUM + "_-", 42) + "." + rand_str(rng, ALNUM + "_-", 32)
    if kind == 7: return "whsec_" + rand_str(rng, ALNUM, 32)
    if kind == 8: return "postgres://admin:" + rand_str(rng, ALNUM + "!@#", 14) + "@db.internal.corp:5432/prod"
    return rand_str(rng, HEX, 40)


def gen_private_name(rng):
    return f"{rng.choice(PRIVATE_FIRST)} {rng.choice(PRIVATE_LAST)}"


def gen_phone(rng):
    a = rng.randint(201, 989)
    b = rng.randint(200, 999)
    c = rng.randint(1000, 9999)
    fmt = rng.randint(0, 3)
    if fmt == 0: return f"+1 ({a}) {b}-{c}"
    if fmt == 1: return f"{a}-{b}-{c}"
    if fmt == 2: return f"{a}.{b}.{c}"
    return f"090-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"


def gen_email(rng, name):
    parts = name.lower().replace("-", "").split()
    dom = rng.choice(["gmail.com", "proton.me", "outlook.com", "fastmail.com", "icloud.com", "company.io", "clinic.org"])
    sep = rng.choice([".", "_", ""])
    num = str(rng.randint(1, 99)) if rng.random() < 0.35 else ""
    return f"{parts[0]}{sep}{parts[-1]}{num}@{dom}"


def gen_address(rng):
    num = rng.randint(12, 9850)
    st = rng.choice(STREETS)
    apt = f", Apt {rng.randint(1, 30)}{rng.choice(['A','B','C',''])}" if rng.random() < 0.4 else ""
    city, state, z = rng.choice(CITIES)
    return f"{num} {st}{apt}, {city}, {state} {z}"


def gen_date(rng):
    y = rng.randint(1955, 2005)
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    mon = ["January","February","March","April","May","June","July","August","September","October","November","December"][m-1]
    return rng.choice([f"{mon} {d}, {y}", f"{m:02d}/{d:02d}/{y}", f"{y}-{m:02d}-{d:02d}"])


def build_docs(n_total=24000, seed=20261217):
    rng = random.Random(seed)
    docs = []

    # 1. Public-vs-Private Person Counterfactual Pairs (8,000 docs = 4,000 clean public + 4,000 private twins!)
    pub_templates = [
        "In 1950, {name} published a landmark paper that reshaped computer science and modern mathematics.",
        "According to the biography of {name}, the original manuscript is archived at the national library.",
        "Students studying {name} often compare those ideas with work by {name2} during the same era.",
        "The keynote lecture quoted {name} while discussing open standards published by {org}.",
        "Wikipedia notes that {name} received international recognition alongside {name2} in the late twentieth century.",
        "In the novel, {name} travels across Europe before meeting {name2} in London.",
        "Critics praised {name}'s direction and compared the film's pacing to classics by {name2}.",
        "Research cited from {org} builds directly on theorems introduced by {name}.",
    ]
    priv_templates = [
        "Hi {name}, please confirm your direct phone {phone} and mailing address {addr} before Friday.",
        "Forwarded from {name} ({email}): updated onboarding packet for employee {name2}.",
        "Patient {name} (DOB: {dob}) checked in at 09:15; emergency contact is {name2} at {phone}.",
        "Dear {name}, your account #{acct} statement was sent to {addr}.",
        "Please ask {name} to sign the lease and send a copy to {email}.",
        "Ticket assigned to {name2}; customer {name} reported billing issue on card ending {acct}.",
        "Call {name} back at {phone} regarding the delivery scheduled for {addr}.",
        "From: {name} <{email}> | To: {name2} | Subject: Reimbursement confirmation for {dob}.",
    ]
    for _ in range(4000):
        n1, n2 = rng.sample(PUBLIC_PEOPLE, 2)
        docs.append(rng.choice(pub_templates).format(name=n1, name2=n2, org=rng.choice(ORGS_WITH_NAMES)))
    for _ in range(4000):
        n1, n2 = gen_private_name(rng), gen_private_name(rng)
        docs.append(rng.choice(priv_templates).format(
            name=n1, name2=n2, phone=gen_phone(rng), email=gen_email(rng, n1),
            addr=gen_address(rng), dob=gen_date(rng), acct=str(rng.randint(10000000, 999999999)),
        ))

    # 2. Secret vs Non-Secret Counterfactual Pairs (8,000 docs = 4,000 clean checksums/SHAs/docs + 4,000 real secrets!)
    clean_sec_templates = [
        "Verify tarball integrity with sha256sum: expected {tok} matching release {ver} in CI logs.",
        "In README.md, set export OPENAI_API_KEY={tok} or replace {tok2} in your local .env template.",
        "Git commit {tok} refactored {ident} to fix memory alignment under macOS 15.",
        "Docker image digest {tok} pulled from {url} in 1.4s; container healthcheck OK.",
        "Unit test fixture {ident} asserts UUID {tok} parses cleanly under {ver} spec.",
        "Benchmark log: node={ident} build={tok} latency=4.2ms throughput=195000 tok/s status=200.",
        "Schema migration added column {ident} with default checksum {tok} and timestamp 2026-12-17T00:00:00Z.",
        "HTTP/2 trace: request_id={tok} upstream=127.0.0.1:8080 handler={ident} cache=HIT.",
    ]
    real_sec_templates = [
        "Set export API_KEY={sec} before running the production sync script against billing.",
        "Authorization: Bearer {sec} -- rotate this token immediately after the incident review.",
        "Found hardcoded credential in deploy.yaml: token={sec} (owner: {name}, {email}).",
        "Database connection string: {sec} -- do not paste into public Slack channels.",
        "Here is my temporary webhook signing secret {sec} and backup key {sec2}.",
        "aws_secret_access_key = {sec} ; region = us-west-2 ; alert contact {email}.",
        "curl -H 'X-Api-Key: {sec}' https://api.internal.example/v2/invoices",
        "Login failed for {name}; reset password to {pwd} and API secret {sec}.",
    ]
    for _ in range(4000):
        docs.append(rng.choice(clean_sec_templates).format(
            tok=rng.choice(CLEAN_NON_SECRETS), tok2=rng.choice(CLEAN_NON_SECRETS),
            ver=rng.choice(["v2.14.3", "RFC-9110", "ISO-8601", "v3.5.0"]),
            ident=rng.choice(CODE_IDENTIFIERS), url="https://docs.python.org/3/library/hashlib.html",
        ))
    for _ in range(4000):
        n1 = gen_private_name(rng)
        docs.append(rng.choice(real_sec_templates).format(
            sec=gen_real_secret(rng), sec2=gen_real_secret(rng),
            name=n1, email=gen_email(rng, n1), pwd=rand_str(rng, ALNUM + "!@#$%", 14),
        ))

    # 3. Hard Clean Code / Orgs / Dates / Tech Docs vs Subtle Single-Span PII (8,000 docs)
    hard_clean = [
        "The {org} headquarters announced Q4 revenue on {date} following its merger with {org2}.",
        "def {ident}(ctx, cfg): return parse_header(ctx, spec='{ver}', fallback='{tok}')",
        "SELECT id, created_at, status FROM orders WHERE region = 'us-east-1' AND updated_at >= '2026-01-01';",
        "According to {org}, the new campus near Washington Street will open in September 2027.",
        "Release notes for {ver}: thanks to {name} and {name2} for reviewing pull request #4182.",
        "Contact our public press office via https://example.org/press or see RFC 9110 section 15.3.",
        "Error 502 in {ident}: upstream timeout after 3000ms on cluster prod-eu-west-2.",
        "The 1998 paper by {name} at {org} established bounds cited in {ver}.",
    ]
    subtle_pii = [
        "Please let {name} know the package arrived.",
        "My personal email is {email} if you need to reach me after work.",
        "Send the signed contract to {addr} attention {name}.",
        "Born on {dob}, {name} applied under reference account {acct}.",
        "Text me at {phone} when you land.",
        "Private note from {name}: use backup token {sec} tonight.",
        "Update {name}'s payroll routing number to {acct} effective next Monday.",
        "Customer {name} lives at {addr} and prefers SMS at {phone}.",
    ]
    for _ in range(4000):
        o1, o2 = rng.sample(ORGS_WITH_NAMES, 2)
        n1, n2 = rng.sample(PUBLIC_PEOPLE, 2)
        docs.append(rng.choice(hard_clean).format(
            org=o1, org2=o2, name=n1, name2=n2,
            date=rng.choice(["January 15, 2026", "March 3, 2025", "October 22, 2024", "2026-12-17"]),
            ident=rng.choice(CODE_IDENTIFIERS), ver=rng.choice(["v1.8.2", "v3.0.1", "RFC-9110"]),
            tok=rng.choice(CLEAN_NON_SECRETS),
        ))
    for _ in range(4000):
        n1 = gen_private_name(rng)
        docs.append(rng.choice(subtle_pii).format(
            name=n1, email=gen_email(rng, n1), addr=gen_address(rng),
            dob=gen_date(rng), acct=str(rng.randint(100000000, 9999999999)),
            phone=gen_phone(rng), sec=gen_real_secret(rng),
        ))

    rng.shuffle(docs)
    return docs[:n_total]


def main():
    os.makedirs("train/data", exist_ok=True)
    docs = build_docs(24000)
    with open(OUT_TXT, "w") as f:
        for d in docs:
            f.write(d.replace("\n", " ") + "\n")
    print(f"Wrote {len(docs):,} ArtDistill counterfactual docs to {OUT_TXT}")
    t0 = time.time()
    subprocess.run(
        ["./pf", "--no-screen", "--lines", "--stats", "--dump-teacher", OUT_BIN, "-f", OUT_TXT],
        check=True,
    )
    print(f"Teacher-labeled {OUT_BIN} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
