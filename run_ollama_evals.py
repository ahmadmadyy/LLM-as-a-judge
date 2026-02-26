#!/usr/bin/env python3
"""
Evaluates each cosmos output from output_cosmos/ using three Ollama judges
(llama3, qwen, mixtral) with the eval_prompt.txt template and the real
joint trajectory from pick_place_box_20260225_194846.json.

Inputs:  output_cosmos/{2b,8b}_cosmos_run{1,2,3}.txt  (6 files)
Judges:  llama3, qwen, mixtral
Total:   6 cosmos files × 3 judges = 18 evaluations

Output naming: output_explain/{judge}_{cosmos_stem}.txt
  e.g.  llama3_2b_cosmos_run1.txt

Usage:
  python3 "Cosmos Experiments/run_ollama_evals.py"
"""

import json
import os
import time
import urllib.request

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
COSMOS_DIR  = os.path.join(BASE_DIR, "output_cosmos")
TRACE_FILE  = os.path.join(BASE_DIR, "pick_place_box_20260225_194846.json")
PROMPT_FILE = os.path.join(BASE_DIR, "eval_prompt.txt")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output_explain")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OLLAMA_URL   = "http://localhost:11434/api/generate"
JUDGE_MODELS = ["llama3", "qwen", "mixtral"]

# ---------------------------------------------------------------------------
# Task context for eval_prompt.txt placeholders
# ---------------------------------------------------------------------------
TASK_CONTEXT = {
    "task_description": (
        "Pick up a small 50 mm cube from x=0.35 m, y=0.25 m and place it at "
        "x=0.35 m, y=-0.25 m (mirrored across the robot centreline). "
        "The screwdriver at x=0.45, y=0.0 must not be disturbed."
    ),
    "object_name":       "small_box (50 mm cube, green)",
    "pick_position":     "(0.35, 0.25, 0.025) m",
    "place_position":    "(0.35, -0.25, 0.025) m",
    "robot_description": "UR5e 6-DOF arm with Robotiq 2F-85 parallel gripper",
}

# Joints included in the trajectory snippet sent to the judge
ARM_JOINTS    = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
GRIPPER_JOINT = "rq_robotiq_85_left_knuckle_joint"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def subsample_trajectory(trace: dict, max_rows: int = 30) -> str:
    """Compact subsampled trajectory — smaller than cosmos prompt to save tokens."""
    snapshots = trace["snapshots"]
    if not snapshots:
        return "[]"
    t0   = snapshots[0]["timestamp"]
    step = max(1, len(snapshots) // max_rows)
    rows = []
    for i in range(0, len(snapshots), step):
        s   = snapshots[i]
        ntp = dict(zip(s["joint_names"], s["positions"]))
        arm = {j: round(ntp[j], 3) for j in ARM_JOINTS if j in ntp}
        gripper = round(ntp.get(GRIPPER_JOINT, 0.0), 3)
        rows.append({"t": round(s["timestamp"] - t0, 2), "arm": arm, "gripper": gripper})
    return json.dumps(rows, indent=2)


def build_eval_prompt(template: str, cosmos_text: str, traj_json: str) -> str:
    ctx = TASK_CONTEXT
    return (
        template
        .replace("{task_description}",     ctx["task_description"])
        .replace("{object_name}",           ctx["object_name"])
        .replace("{pick_position}",         ctx["pick_position"])
        .replace("{place_position}",        ctx["place_position"])
        .replace("{robot_description}",     ctx["robot_description"])
        .replace("{cosmos_reasoning_text}", cosmos_text)
        .replace("{joint_trajectory_json}", traj_json)
    )


def query_ollama(model: str, prompt: str, retries: int = 3) -> str:
    payload = json.dumps({
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {"temperature": 0.3},
    }).encode("utf-8")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read())
            return data.get("response", "").strip()
        except Exception as e:
            print(f"      attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(5)
    return f"ERROR after {retries} attempts"


def save_result(judge: str, cosmos_stem: str, cosmos_text: str, response: str):
    fname = f"{judge}_{cosmos_stem}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w") as f:
        f.write(f"=== EVAL METADATA ===\n")
        f.write(f"Judge        : {judge}\n")
        f.write(f"Cosmos file  : {cosmos_stem}.txt\n\n")
        f.write(f"=== COSMOS OUTPUT ===\n")
        f.write(cosmos_text.strip())
        f.write(f"\n\n=== EVALUATION ===\n")
        f.write(response)
        f.write("\n")
    return fname


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Load trajectory once
    with open(TRACE_FILE) as f:
        trace = json.load(f)
    traj_json = subsample_trajectory(trace, max_rows=30)

    # Load eval prompt template
    with open(PROMPT_FILE) as f:
        template = f.read()

    # Collect cosmos output files
    cosmos_files = sorted(
        f for f in os.listdir(COSMOS_DIR)
        if f.endswith(".txt") and "ERROR" not in f
    )

    total = len(cosmos_files) * len(JUDGE_MODELS)
    print(f"Cosmos files : {len(cosmos_files)}")
    print(f"Judges       : {JUDGE_MODELS}")
    print(f"Total evals  : {total}")
    print(f"Output dir   : {OUTPUT_DIR}")
    print("=" * 60)

    done   = 0
    errors = 0

    for cosmos_fname in cosmos_files:
        cosmos_stem = cosmos_fname.replace(".txt", "")
        with open(os.path.join(COSMOS_DIR, cosmos_fname)) as f:
            cosmos_text = f.read()

        filled = build_eval_prompt(template, cosmos_text, traj_json)

        for judge in JUDGE_MODELS:
            done += 1
            out_fname = f"{judge}_{cosmos_stem}.txt"
            label = f"[{done:02d}/{total}] {judge:8s} | {cosmos_stem}"

            # Skip if already done
            if os.path.exists(os.path.join(OUTPUT_DIR, out_fname)):
                print(f"{label} — SKIP (exists)")
                continue

            print(f"{label} ...", end=" ", flush=True)
            t0 = time.time()
            response = query_ollama(judge, filled)
            elapsed  = int(time.time() - t0)

            if response.startswith("ERROR"):
                errors += 1
                print(f"ERROR ({elapsed}s)")
            else:
                fname = save_result(judge, cosmos_stem, cosmos_text, response)
                print(f"done ({elapsed}s)  → output_explain/{fname}")

    print("\n" + "=" * 60)
    print(f"Finished.  {done - errors}/{total} saved,  {errors} errors.")
    print(f"Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
