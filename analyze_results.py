#!/usr/bin/env python3
"""
Parse all evaluation outputs and produce a comprehensive summary.

Experiment structure:
  Stage 1 — Cosmos Reasoning (6 outputs):
    output_cosmos/  {2b,8b}_cosmos_run{1,2,3}.txt

  Stage 2 — LLM Judge Evaluations:
    output_explain/ llama3 / mixtral / qwen  (18 files each judge × 3 runs, 1 per cosmos file)
    gemini/         gemini-2.5-flash          (6 files, 1 per cosmos file)
    gpt5/           gpt-5                     (6 files, 1 per cosmos file)

  NOTE: qwen outputs were corrupted/garbled — excluded from analysis.

Score dimensions (eval_prompt.txt rubric, 1–5 each):
  A. Reasoning Quality  : spatial_awareness, plan_coherence, safety_awareness
  B. Trajectory Quality : goal_achievement, efficiency, smoothness
  C. Alignment          : consistency
"""

import os, re, json
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── helpers ──────────────────────────────────────────────────────────────────

def extract_json(text):
    """Pull the first JSON object out of a text blob."""
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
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
    if isinstance(val, (int, float)):
        return float(val)
    return None

def parse_overall(obj):
    raw = obj.get("overall_score")
    if raw is None:
        return None
    if isinstance(raw, str):
        m = re.search(r"[\d.]+", raw)
        raw = float(m.group()) if m else None
    else:
        raw = float(raw)
    if raw is not None and raw <= 1.0:
        raw = raw * 5
    return raw

def extract_scores_from_prose(text):
    """Extract scores from llama3-style prose output."""
    def find(pattern):
        m = re.search(pattern, text, re.IGNORECASE)
        return float(m.group(1)) if m else None

    scores = {
        "spatial_awareness":  find(r"spatial awareness[^:]*:\s*(\d)"),
        "plan_coherence":     find(r"plan coherence[^:]*:\s*(\d)"),
        "safety_awareness":   find(r"safety awareness[^:]*:\s*(\d)"),
        "goal_achievement":   find(r"goal achievement[^:]*:\s*(\d)"),
        "efficiency":         find(r"(?<!\w)efficiency[^:]*:\s*(\d)"),
        "smoothness":         find(r"smoothness[^:]*:\s*(\d)"),
        "consistency":        find(r"consistency[^:]*:\s*(\d)"),
    }
    # overall
    m = re.search(r"overall[^:]*:\s*([\d.]+)\s*(?:/\s*5)?", text, re.IGNORECASE)
    scores["overall_score"] = float(m.group(1)) if m else None
    return scores

def compute_avg_score(d):
    """Average available dimensions as the overall (fallback)."""
    keys = ["spatial_awareness","plan_coherence","safety_awareness",
            "goal_achievement","efficiency","smoothness","consistency"]
    vals = [d[k] for k in keys if d.get(k) is not None]
    return round(sum(vals)/len(vals), 2) if vals else None

# ── file parsers ──────────────────────────────────────────────────────────────

records = []

def read_eval_section(fpath):
    """Return only the text after '=== EVALUATION ==='."""
    text = open(fpath).read()
    idx = text.rfind("=== EVALUATION ===")
    return text[idx+18:].strip() if idx >= 0 else text.strip()

def add_record(judge, cosmos_model, cosmos_run, fpath):
    eval_text = read_eval_section(fpath)
    obj = extract_json(eval_text)
    if obj:
        sp = get_score(obj, "spatial_awareness")
        co = get_score(obj, "plan_coherence")
        sa = get_score(obj, "safety_awareness")
        ga = get_score(obj, "goal_achievement")
        ef = get_score(obj, "efficiency")
        sm = get_score(obj, "smoothness")
        cn = get_score(obj, "consistency")
        ov = parse_overall(obj)
    else:
        # Try prose extraction (llama3)
        d  = extract_scores_from_prose(eval_text)
        sp, co, sa = d["spatial_awareness"], d["plan_coherence"], d["safety_awareness"]
        ga, ef, sm = d["goal_achievement"],  d["efficiency"],     d["smoothness"]
        cn         = d["consistency"]
        ov         = d["overall_score"]

    if all(v is None for v in [sp, co, sa, ga, ef, sm, cn, ov]):
        return  # skip unparseable (qwen corrupted)

    if ov is None:
        ov = compute_avg_score({"spatial_awareness": sp, "plan_coherence": co,
                                "safety_awareness": sa, "goal_achievement": ga,
                                "efficiency": ef, "smoothness": sm, "consistency": cn})
    records.append(dict(
        judge=judge, cosmos_model=cosmos_model, cosmos_run=cosmos_run,
        spatial=sp, coherence=co, safety=sa,
        goal=ga, efficiency=ef, smoothness=sm, consistency=cn,
        overall=ov,
    ))

# output_explain: llama3, mixtral (qwen excluded — corrupted)
EXPLAIN_DIR = os.path.join(BASE_DIR, "output_explain")
for fname in sorted(os.listdir(EXPLAIN_DIR)):
    if not fname.endswith(".txt"):
        continue
    m = re.match(r"(llama3|mixtral)_(2b|8b)_cosmos_run(\d+)\.txt", fname)
    if not m:
        continue
    judge, cosmos_model, cosmos_run = m.groups()
    add_record(judge, cosmos_model, f"run{cosmos_run}", os.path.join(EXPLAIN_DIR, fname))

# gemini
GEMINI_DIR = os.path.join(BASE_DIR, "gemini")
for fname in sorted(os.listdir(GEMINI_DIR)):
    if not fname.endswith(".txt"):
        continue
    m = re.match(r"gemini_(2b|8b)_cosmos_run(\d+)\.txt", fname)
    if not m:
        continue
    cosmos_model, cosmos_run = m.groups()
    add_record("gemini-2.5-flash", cosmos_model, f"run{cosmos_run}", os.path.join(GEMINI_DIR, fname))

# gpt5
GPT5_DIR = os.path.join(BASE_DIR, "gpt5")
for fname in sorted(os.listdir(GPT5_DIR)):
    if not fname.endswith(".txt"):
        continue
    m = re.match(r"gpt5_(2b|8b)_cosmos_run(\d+)\.txt", fname)
    if not m:
        continue
    cosmos_model, cosmos_run = m.groups()
    add_record("gpt-5", cosmos_model, f"run{cosmos_run}", os.path.join(GPT5_DIR, fname))

print(f"Total records parsed: {len(records)}")
print(f"  (qwen excluded — all 6 outputs were corrupted/garbled)\n")

# ── aggregation helpers ───────────────────────────────────────────────────────

def avg(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals)/len(vals), 2) if vals else float("nan")

def group_avg(recs, key_fn, val_key):
    buckets = defaultdict(list)
    for r in recs:
        buckets[key_fn(r)].append(r[val_key])
    return {k: avg(v) for k, v in sorted(buckets.items())}

all_judges = sorted(set(r["judge"] for r in records))
by_judge   = group_avg(records, lambda r: r["judge"], "overall")

# ── Section 1: Per-judge overall ──────────────────────────────────────────────

print("=" * 66)
print("1. AVERAGE OVERALL SCORE BY JUDGE  (scale 1–5)")
print("=" * 66)
for judge, score in sorted(by_judge.items(), key=lambda x: -x[1]):
    bar = "█" * int(round(score * 4))
    n   = len([r for r in records if r["judge"] == judge])
    print(f"  {judge:<22} {score:.2f}  {bar}  (n={n})")

# ── Section 2: Per cosmos model ───────────────────────────────────────────────

print()
print("=" * 66)
print("2. AVERAGE OVERALL SCORE BY COSMOS MODEL SIZE")
print("=" * 66)
by_cosmos = group_avg(records, lambda r: r["cosmos_model"], "overall")
for cm, score in sorted(by_cosmos.items()):
    bar = "█" * int(round(score * 4))
    n   = len([r for r in records if r["cosmos_model"] == cm])
    print(f"  Cosmos-{cm:<18} {score:.2f}  {bar}  (n={n})")

# ── Section 3: Dimensions × Judge ────────────────────────────────────────────

DIMS = [("spatial","Spatial"),("coherence","Coherence"),("safety","Safety"),
        ("goal","Goal"),("efficiency","Effic."),("smoothness","Smooth"),
        ("consistency","Consist."),("overall","Overall")]

print()
print("=" * 90)
print("3. SCORE BY DIMENSION AND JUDGE  (1–5 scale; — = not scored by this judge)")
hdr = f"  {'Judge':<22}" + "".join(f"{label:>9}" for _, label in DIMS)
print(hdr)
print("-" * 90)
for j in sorted(all_judges, key=lambda x: -by_judge.get(x, 0)):
    sub  = [r for r in records if r["judge"] == j]
    row  = f"  {j:<22}"
    for key, _ in DIMS:
        v = avg([r[key] for r in sub])
        row += f"  {'—':>7}" if v != v else f"  {v:>7.2f}"
    print(row)

# ── Section 4: Judge × Cosmos model matrix ────────────────────────────────────

print()
print("=" * 66)
print("4. JUDGE × COSMOS MODEL MATRIX  (overall avg)")
print(f"  {'Judge':<22} {'2b':>7} {'8b':>7} {'Δ(8b−2b)':>10}")
print("-" * 52)
for j in sorted(all_judges, key=lambda x: -by_judge.get(x, 0)):
    s2b = avg([r["overall"] for r in records if r["judge"]==j and r["cosmos_model"]=="2b"])
    s8b = avg([r["overall"] for r in records if r["judge"]==j and r["cosmos_model"]=="8b"])
    delta = s8b - s2b if (s2b == s2b and s8b == s8b) else float("nan")
    print(f"  {j:<22} {s2b:>7.2f} {s8b:>7.2f} {delta:>+10.2f}")

# ── Section 5: Big vs Small judge leniency ────────────────────────────────────

print()
print("=" * 66)
print("5. BIG MODELS vs SMALL LOCAL MODELS — JUDGE LENIENCY")
print("=" * 66)

big_judges   = ["gemini-2.5-flash", "gpt-5"]
small_judges = ["llama3", "mixtral"]   # qwen excluded

big_recs   = [r for r in records if r["judge"] in big_judges]
small_recs = [r for r in records if r["judge"] in small_judges]

for label, recs in [("Big models (gemini + gpt-5)", big_recs),
                    ("Small local (llama3 + mixtral)", small_recs)]:
    print(f"\n  {label}:")
    for key, name in [("spatial","Spatial"),("coherence","Coherence"),
                      ("safety","Safety"),("goal","Goal Achievement"),
                      ("efficiency","Efficiency"),("smoothness","Smoothness"),
                      ("consistency","Consistency"),("overall","Overall")]:
        v = avg([r[key] for r in recs])
        print(f"    {name:<18}: {v:.2f}")

diff = avg([r["overall"] for r in big_recs]) - avg([r["overall"] for r in small_recs])
print(f"\n  Δ (Big − Small): {diff:+.2f}  "
      f"{'→ Big models score HIGHER' if diff > 0 else '→ Small models score HIGHER'}")

# ── Section 6: 2b vs 8b per-dimension breakdown ───────────────────────────────

print()
print("=" * 66)
print("6. COSMOS 2b vs 8b — PER-DIMENSION BREAKDOWN  (all judges)")
print(f"  {'Dimension':<20} {'2b':>7} {'8b':>7} {'Δ(8b−2b)':>10}")
print("-" * 52)
for key, name in DIMS:
    v2b = avg([r[key] for r in records if r["cosmos_model"]=="2b"])
    v8b = avg([r[key] for r in records if r["cosmos_model"]=="8b"])
    delta = v8b - v2b if (v2b == v2b and v8b == v8b) else float("nan")
    print(f"  {name:<20} {v2b:>7.2f} {v8b:>7.2f} {delta:>+10.2f}")

# ── Section 7: Per-run stability ──────────────────────────────────────────────

print()
print("=" * 66)
print("7. COSMOS RUN CONSISTENCY  (same prompt, 3 runs — are scores stable?)")
print(f"  {'Model':<8} {'Run1':>8} {'Run2':>8} {'Run3':>8} {'StdDev':>9}")
print("-" * 50)
for cm in ["2b","8b"]:
    scores_by_run = {}
    for run in ["run1","run2","run3"]:
        vals = [r["overall"] for r in records
                if r["cosmos_model"]==cm and r["cosmos_run"]==run]
        scores_by_run[run] = avg(vals)
    vals_all = [v for v in scores_by_run.values() if v==v]
    mean = sum(vals_all)/len(vals_all) if vals_all else float("nan")
    std  = round((sum((x-mean)**2 for x in vals_all)/len(vals_all))**0.5, 3) if vals_all else float("nan")
    row  = f"  {cm:<8}" + "".join(f" {scores_by_run[r]:>8.2f}" for r in ["run1","run2","run3"])
    print(row + f"  {std:>8.3f}")

print()
print("=" * 66)
print("Done.")
