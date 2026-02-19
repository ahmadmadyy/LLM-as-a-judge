#!/usr/bin/env python3
"""
Parse all evaluation outputs and produce a comprehensive summary.
Reads from: outputs_explain/ (llama3/mixtral/qwen), gemini/, gpt5/
"""

import os, re, json
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── helpers ──────────────────────────────────────────────────────────────────

def extract_json(text):
    """Pull the first JSON object out of a text blob."""
    # strip ```json fences
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    # find outermost {...}
    start = text.find("{")
    if start == -1:
        return None
    depth, end = 0, -1
    for i, c in enumerate(text[start:], start):
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        return None
    try:
        return json.loads(text[start:end+1])
    except json.JSONDecodeError:
        return None

def get_score(obj, key):
    val = obj.get(key)
    if isinstance(val, dict):
        return float(val.get("score", 0))
    return None

def parse_overall(obj):
    """Extract overall_score as a 1-5 float (normalise if needed)."""
    raw = obj.get("overall_score")
    if raw is None:
        return None
    if isinstance(raw, str):
        m = re.search(r"[\d.]+", raw)
        raw = float(m.group()) if m else None
    else:
        raw = float(raw)
    # some small models return 0–1 scale; normalise to 1-5
    if raw is not None and raw <= 1.0:
        raw = raw * 5
    return raw

def compute_overall(spatial, coherence, safety):
    """Equal-weight average of the three dimensions (1-5 scale)."""
    vals = [v for v in [spatial, coherence, safety] if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None

# ── file collectors ───────────────────────────────────────────────────────────

records = []   # list of dicts

# --- outputs_explain: llama3 / mixtral / qwen ---
EXPLAIN_DIR = os.path.join(BASE_DIR, "outputs_explain")
for fname in os.listdir(EXPLAIN_DIR):
    if not fname.endswith(".txt"):
        continue
    # llama3_2b_prompt1_run2_eval3.txt
    m = re.match(r"(\w+)_(\w+)_(prompt\d+)_(run\d+)_eval(\d+)\.txt", fname)
    if not m:
        continue
    judge, cosmos_model, prompt_key, cosmos_run, eval_run = m.groups()
    text = open(os.path.join(EXPLAIN_DIR, fname)).read()
    obj  = extract_json(text)
    if obj is None:
        continue
    sp = get_score(obj, "spatial_awareness")
    co = get_score(obj, "plan_coherence")
    sa = get_score(obj, "safety_awareness")
    ov = compute_overall(sp, co, sa)
    records.append(dict(
        judge=judge, cosmos_model=cosmos_model,
        prompt=prompt_key, cosmos_run=cosmos_run,
        spatial=sp, coherence=co, safety=sa, overall=ov,
    ))

# --- gemini ---
GEMINI_DIR = os.path.join(BASE_DIR, "gemini")
for fname in os.listdir(GEMINI_DIR):
    if not fname.endswith(".txt"):
        continue
    m = re.match(r"gemini_(\w+)_(prompt\d+)_(run\d+)\.txt", fname)
    if not m:
        continue
    cosmos_model, prompt_key, cosmos_run = m.groups()
    text = open(os.path.join(GEMINI_DIR, fname)).read()
    obj  = extract_json(text)
    if obj is None:
        continue
    sp = get_score(obj, "spatial_awareness")
    co = get_score(obj, "plan_coherence")
    sa = get_score(obj, "safety_awareness")
    ov = compute_overall(sp, co, sa)
    records.append(dict(
        judge="gemini-2.5-flash", cosmos_model=cosmos_model,
        prompt=prompt_key, cosmos_run=cosmos_run,
        spatial=sp, coherence=co, safety=sa, overall=ov,
    ))

# --- gpt5 ---
GPT5_DIR = os.path.join(BASE_DIR, "gpt5")
for fname in os.listdir(GPT5_DIR):
    if not fname.endswith(".txt"):
        continue
    m = re.match(r"gpt5_(\w+)_(prompt\d+)_(run\d+)\.txt", fname)
    if not m:
        continue
    cosmos_model, prompt_key, cosmos_run = m.groups()
    text = open(os.path.join(GPT5_DIR, fname)).read()
    obj  = extract_json(text)
    if obj is None:
        continue
    sp = get_score(obj, "spatial_awareness")
    co = get_score(obj, "plan_coherence")
    sa = get_score(obj, "safety_awareness")
    ov = compute_overall(sp, co, sa)
    records.append(dict(
        judge="gpt-5", cosmos_model=cosmos_model,
        prompt=prompt_key, cosmos_run=cosmos_run,
        spatial=sp, coherence=co, safety=sa, overall=ov,
    ))

print(f"Total records parsed: {len(records)}\n")

# ── aggregation helpers ───────────────────────────────────────────────────────

def avg(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else float("nan")

def group_avg(recs, key_fn, val_key):
    buckets = defaultdict(list)
    for r in recs:
        buckets[key_fn(r)].append(r[val_key])
    return {k: avg(v) for k, v in sorted(buckets.items())}

# ── Section 1: Per-judge overall scores ──────────────────────────────────────

print("=" * 62)
print("1. AVERAGE OVERALL SCORE BY JUDGE MODEL  (scale 1–5)")
print("=" * 62)
by_judge = group_avg(records, lambda r: r["judge"], "overall")
for judge, score in sorted(by_judge.items(), key=lambda x: -x[1]):
    bar = "█" * int(round(score * 4))
    print(f"  {judge:<20} {score:.2f}  {bar}")

# ── Section 2: Per cosmos-model scores ───────────────────────────────────────

print()
print("=" * 62)
print("2. AVERAGE OVERALL SCORE BY COSMOS MODEL  (scale 1–5)")
print("=" * 62)
by_cosmos = group_avg(records, lambda r: r["cosmos_model"], "overall")
for cm, score in sorted(by_cosmos.items()):
    bar = "█" * int(round(score * 4))
    print(f"  Cosmos-{cm:<15} {score:.2f}  {bar}")

# ── Section 3: Per prompt ─────────────────────────────────────────────────────

print()
print("=" * 62)
print("3. AVERAGE OVERALL SCORE BY PROMPT  (scale 1–5)")
print("=" * 62)
prompt_labels = {
    "prompt1": "Prompt 1 – Fragile vial pick/place",
    "prompt2": "Prompt 2 – M4 screw insertion",
    "prompt3": "Prompt 3 – Keep-out zone pick/place",
}
by_prompt = group_avg(records, lambda r: r["prompt"], "overall")
for p, score in sorted(by_prompt.items()):
    bar = "█" * int(round(score * 4))
    print(f"  {prompt_labels.get(p, p):<38} {score:.2f}  {bar}")

# ── Section 4: Per dimension, per judge ──────────────────────────────────────

print()
print("=" * 62)
print("4. SCORE BY DIMENSION AND JUDGE")
print(f"{'Judge':<22} {'Spatial':>8} {'Coherence':>10} {'Safety':>8} {'Overall':>8}")
print("-" * 62)
all_judges = sorted(set(r["judge"] for r in records))
for j in sorted(all_judges, key=lambda x: -by_judge.get(x, 0)):
    sub = [r for r in records if r["judge"] == j]
    sp  = avg([r["spatial"]  for r in sub])
    co  = avg([r["coherence"] for r in sub])
    sa  = avg([r["safety"]   for r in sub])
    ov  = avg([r["overall"]  for r in sub])
    print(f"  {j:<20} {sp:>8.2f} {co:>10.2f} {sa:>8.2f} {ov:>8.2f}")

# ── Section 5: Cosmos model × Prompt breakdown ────────────────────────────────

print()
print("=" * 62)
print("5. COSMOS MODEL × PROMPT BREAKDOWN  (all judges combined)")
print(f"{'':25} {'2b':>6} {'8b':>6}")
print("-" * 40)
for p in ["prompt1", "prompt2", "prompt3"]:
    scores = {}
    for cm in ["2b", "8b"]:
        sub = [r for r in records if r["prompt"] == p and r["cosmos_model"] == cm]
        scores[cm] = avg([r["overall"] for r in sub])
    label = prompt_labels.get(p, p)[:24]
    print(f"  {label:<23} {scores['2b']:>6.2f} {scores['8b']:>6.2f}")

# ── Section 6: Big vs Small model judges comparison ──────────────────────────

print()
print("=" * 62)
print("6. BIG MODELS vs SMALL MODELS — JUDGE LENIENCY")
print("=" * 62)

big_judges   = ["gemini-2.5-flash", "gpt-5"]
small_judges = ["llama3", "mixtral", "qwen"]

big_recs   = [r for r in records if r["judge"] in big_judges]
small_recs = [r for r in records if r["judge"] in small_judges]

print(f"\n  Big models   ({', '.join(big_judges)}):")
print(f"    Spatial   : {avg([r['spatial']  for r in big_recs]):.2f}")
print(f"    Coherence : {avg([r['coherence'] for r in big_recs]):.2f}")
print(f"    Safety    : {avg([r['safety']   for r in big_recs]):.2f}")
print(f"    Overall   : {avg([r['overall']  for r in big_recs]):.2f}")

print(f"\n  Small models ({', '.join(small_judges)}):")
print(f"    Spatial   : {avg([r['spatial']  for r in small_recs]):.2f}")
print(f"    Coherence : {avg([r['coherence'] for r in small_recs]):.2f}")
print(f"    Safety    : {avg([r['safety']   for r in small_recs]):.2f}")
print(f"    Overall   : {avg([r['overall']  for r in small_recs]):.2f}")

diff = avg([r['overall'] for r in big_recs]) - avg([r['overall'] for r in small_recs])
print(f"\n  Δ (Big − Small): {diff:+.2f}  {'→ Big models score HIGHER' if diff > 0 else '→ Small models score HIGHER'}")

# ── Section 7: Per-judge × per-cosmos breakdown ───────────────────────────────

print()
print("=" * 62)
print("7. JUDGE × COSMOS MODEL MATRIX  (overall avg)")
print(f"{'Judge':<22} {'2b':>6} {'8b':>6} {'Δ(8b-2b)':>10}")
print("-" * 42)
for j in sorted(all_judges, key=lambda x: -by_judge.get(x, 0)):
    sub2b = avg([r["overall"] for r in records if r["judge"]==j and r["cosmos_model"]=="2b"])
    sub8b = avg([r["overall"] for r in records if r["judge"]==j and r["cosmos_model"]=="8b"])
    delta = sub8b - sub2b if (sub2b == sub2b and sub8b == sub8b) else float("nan")
    print(f"  {j:<20} {sub2b:>6.2f} {sub8b:>6.2f} {delta:>+10.2f}")

print()
print("=" * 62)
print("Done.")
