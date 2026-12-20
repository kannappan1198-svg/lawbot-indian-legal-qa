"""
LawBot - Phase 1: Dataset Preparation
Usage:  python phase1_prepare.py [DATA_DIR] [OUT_DIR]
Input : constitution_qa.json, crpc_qa.json, ipc_qa.json  (in DATA_DIR)
Output: lawbot_cleaned.jsonl  (all rows, with a 'split' field)
        train.jsonl / val.jsonl  (80:20, stratified by source)
        preprocessing_report.md  (one-page report)
"""
import json, re, sys, os, random, argparse
from pathlib import Path
from collections import Counter

# Inside Colab/Jupyter, sys.argv holds the kernel file ("-f kernel-xxx.json"),
# so ignore argv there and use env vars / defaults instead.
IN_NOTEBOOK = ("ipykernel" in sys.modules) or ("google.colab" in sys.modules) or ("-f" in sys.argv)
if IN_NOTEBOOK:
    DATA_DIR = Path(os.environ.get("LAWBOT_DATA", "/content"))
    OUT_DIR = Path(os.environ.get("LAWBOT_OUT", "/content/lawbot_out"))
else:
    _ap = argparse.ArgumentParser()
    _ap.add_argument("data_dir", nargs="?", default=".")
    _ap.add_argument("out_dir", nargs="?", default="lawbot_out")
    _a = _ap.parse_args()
    DATA_DIR, OUT_DIR = Path(_a.data_dir), Path(_a.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Data dir: {DATA_DIR.resolve()}\nOut dir : {OUT_DIR.resolve()}")
SEED, VAL_FRAC = 42, 0.20

FILES = {
    "Constitution": "constitution_qa.json",
    "CrPC": "crpc_qa.json",
    "IPC": "ipc_qa.json",
}
Q_KEYS = ("instruction", "question", "input", "prompt", "query")
A_KEYS = ("output", "answer", "response", "completion")

# Matches: Section 302, Sec. 124A, Sections 60-81, Article 21, Articles 14 to 18
REF_RE = re.compile(
    r"\b(?:Sections?|Sec\.?|Articles?|Art\.?)\s*\d+[A-Za-z]*"
    r"(?:\s*(?:[-–]|to|and|,)\s*\d+[A-Za-z]*)*",
    flags=re.IGNORECASE,
)


def find_file(folder: Path, fname: str):
    """Look for fname in folder, then recursively (case-insensitive)."""
    direct = folder / fname
    if direct.exists():
        return direct
    for p in folder.rglob("*"):
        if p.is_file() and p.name.lower() == fname.lower():
            return p
    return None


def load_records(path: Path):
    """Handle a list of dicts, or a dict wrapping a list, or JSON Lines."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(l) for l in text.splitlines() if l.strip()]
    if isinstance(data, dict):
        list_vals = [v for v in data.values() if isinstance(v, list)]
        data = list_vals[0] if list_vals else [data]
    return data


def pick(rec: dict, keys):
    for k in keys:
        if k in rec and rec[k] is not None:
            return str(rec[k])
    return ""


def clean(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"<[^>]+>", " ", s)          # stray HTML
    s = re.sub(r"\s+", " ", s)              # collapse whitespace
    return s.strip()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def extract_refs(*texts):
    found = []
    for t in texts:
        found += [re.sub(r"\s+", " ", m.group(0)).strip() for m in REF_RE.finditer(t)]
    return sorted(set(found))


def main():
    stats = Counter()
    per_source_raw, per_source_kept = Counter(), Counter()
    seen_q, seen_pair = set(), set()
    rows = []

    for source, fname in FILES.items():
        fpath = find_file(DATA_DIR, fname)
        if fpath is None:
            print(f"[WARN] {fname} not found under {DATA_DIR.resolve()}, skipping")
            continue
        print(f"[OK] {source}: {fpath}")
        for rec in load_records(fpath):
            per_source_raw[source] += 1
            q, a = clean(pick(rec, Q_KEYS)), clean(pick(rec, A_KEYS))
            if not q or not a:
                stats["dropped_empty"] += 1
                continue
            if len(a.split()) < 3:
                stats["dropped_too_short"] += 1
                continue
            pair = (norm_key(q), norm_key(a))
            if pair in seen_pair:
                stats["dropped_exact_duplicate"] += 1
                continue
            if pair[0] in seen_q:
                stats["dropped_duplicate_question"] += 1
                continue
            seen_pair.add(pair)
            seen_q.add(pair[0])
            per_source_kept[source] += 1
            rows.append({
                "instruction": q,
                "output": a,
                "source": source,
                "sections": extract_refs(q, a),
            })

    if not rows:
        sys.exit(f"No records loaded. Looked in: {DATA_DIR.resolve()}\nFiles there: {[p.name for p in DATA_DIR.glob('*')][:20]}")

    # ---- stratified 80:20 split by source ----
    random.seed(SEED)
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    for src, items in by_src.items():
        random.shuffle(items)
        n_val = max(1, int(round(len(items) * VAL_FRAC)))
        for i, r in enumerate(items):
            r["split"] = "val" if i < n_val else "train"

    random.shuffle(rows)

    def dump(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(OUT_DIR / "lawbot_cleaned.jsonl", rows)
    dump(OUT_DIR / "train.jsonl", [r for r in rows if r["split"] == "train"])
    dump(OUT_DIR / "val.jsonl", [r for r in rows if r["split"] == "val"])

    # ---- report ----
    n_train = sum(r["split"] == "train" for r in rows)
    n_val = len(rows) - n_train
    with_refs = sum(bool(r["sections"]) for r in rows)
    q_len = [len(r["instruction"].split()) for r in rows]
    a_len = [len(r["output"].split()) for r in rows]
    avg = lambda x: sum(x) / len(x)

    lines = [
        "# LawBot - Phase 1 Preprocessing Report", "",
        "## Source counts", "",
        "| Source | Raw | After cleaning | Train | Val |",
        "|---|---|---|---|---|",
    ]
    for src in FILES:
        tr = sum(1 for r in rows if r["source"] == src and r["split"] == "train")
        va = sum(1 for r in rows if r["source"] == src and r["split"] == "val")
        lines.append(f"| {src} | {per_source_raw[src]} | {per_source_kept[src]} | {tr} | {va} |")
    lines += [
        f"| **Total** | **{sum(per_source_raw.values())}** | **{len(rows)}** | **{n_train}** | **{n_val}** |",
        "", "## Cleaning steps", "",
        "1. Unified field names to `instruction` / `output` / `source`",
        "2. Stripped HTML, non-breaking spaces and extra whitespace",
        "3. Dropped empty or very short answers (<3 words)",
        "4. Deduplicated on normalized question+answer, then on question alone",
        "5. Extracted section/article references into a `sections` field",
        "6. Stratified 80:20 split by source (seed 42)",
        "", "## Rows dropped", "",
        "| Reason | Count |", "|---|---|",
    ]
    for k in ("dropped_empty", "dropped_too_short", "dropped_exact_duplicate", "dropped_duplicate_question"):
        lines.append(f"| {k.replace('dropped_', '').replace('_', ' ')} | {stats[k]} |")
    lines += [
        "", "## Quick stats", "",
        f"- Rows with section/article references: {with_refs} ({100 * with_refs / len(rows):.1f}%)",
        f"- Avg question length: {avg(q_len):.1f} words, avg answer length: {avg(a_len):.1f} words",
        f"- Max answer length: {max(a_len)} words",
    ]
    (OUT_DIR / "preprocessing_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()