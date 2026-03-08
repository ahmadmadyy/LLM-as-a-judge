#!/usr/bin/env python3
"""
Evaluates each cosmos output from output_cosmos/ using Gemini as a judge,
with eval_prompt.txt and the real joint trajectory.

Inputs:  output_cosmos/{2b,8b}_cosmos_run{1,2,3}.txt  (6 files)
Judge:   gemini-2.5-flash
Total:   6 evaluations

Output naming: gemini/gemini_{cosmos_stem}.txt
  e.g.  gemini/gemini_2b_cosmos_run1.txt

Usage:
  python3 "Cosmos Experiments/run_gemini_evals.py"
"""

import json
import os
import time
import urllib.request
import urllib.error

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
COSMOS_DIR  = os.path.join(BASE_DIR, "output_cosmos")
TRACE_FILE  = os.path.join(BASE_DIR, "pick_place_box_20260225_194846.json")
PROMPT_FILE = os.path.join(BASE_DIR, "eval_prompt.txt")
OUTPUT_DIR  = os.path.join(BASE_DIR, "gemini")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load API key from .env (never commit the key directly)
def _load_env_key(env_file: str, key: str) -> str:
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{key} not found in {env_file}")

GEMINI_API_KEY = _load_env_key(os.path.join(BASE_DIR, ".env"), "GEMINI_API_KEY")
GEMINI_MODEL   = "gemini-2.5-flash"
GEMINI_URL     = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
)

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

ARM_JOINTS    = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
GRIPPER_JOINT = "rq_robotiq_85_left_knuckle_joint"


def subsample_trajectory(trace: dict, max_rows: int = 30) -> str:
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


def query_gemini(prompt: str, retries: int = 3) -> str:
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 16384},
    }).encode("utf-8")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                GEMINI_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            print(f"\n      HTTP {e.code} on attempt {attempt}: {body[:200]}")
            if e.code == 400:
                return f"ERROR HTTP {e.code}: {body[:200]}"
            if e.code in (429, 503) and attempt < retries:
                time.sleep(30 * attempt)
            elif attempt >= retries:
                return f"ERROR HTTP {e.code}: {body[:200]}"
        except Exception as e:
            print(f"\n      attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(5)
            else:
                return f"ERROR: {e}"
    return "ERROR: all retries exhausted"


def save_result(cosmos_stem: str, cosmos_text: str, response: str) -> str:
    fname = f"gemini_{cosmos_stem}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w") as f:
        f.write(f"=== EVAL METADATA ===\n")
        f.write(f"Judge        : {GEMINI_MODEL}\n")
        f.write(f"Cosmos file  : {cosmos_stem}.txt\n\n")
        f.write(f"=== COSMOS OUTPUT ===\n")
        f.write(cosmos_text.strip())
        f.write(f"\n\n=== EVALUATION ===\n")
        f.write(response)
        f.write("\n")
    return fname


def main():
    with open(TRACE_FILE) as f:
        trace = json.load(f)
    traj_json = subsample_trajectory(trace, max_rows=30)

    with open(PROMPT_FILE) as f:
        template = f.read()

    cosmos_files = sorted(
        f for f in os.listdir(COSMOS_DIR)
        if f.endswith(".txt") and "ERROR" not in f
    )

    total = len(cosmos_files)
    print(f"Cosmos files : {total}")
    print(f"Judge model  : {GEMINI_MODEL}")
    print(f"Total evals  : {total}")
    print(f"Output dir   : {OUTPUT_DIR}")
    print("=" * 60)

    errors = 0

    for i, cosmos_fname in enumerate(cosmos_files, 1):
        cosmos_stem = cosmos_fname.replace(".txt", "")
        out_fname   = f"gemini_{cosmos_stem}.txt"
        label       = f"[{i:02d}/{total}] {cosmos_stem}"

        if os.path.exists(os.path.join(OUTPUT_DIR, out_fname)):
            print(f"{label} — SKIP (exists)")
            continue

        with open(os.path.join(COSMOS_DIR, cosmos_fname)) as f:
            cosmos_text = f.read()

        filled = build_eval_prompt(template, cosmos_text, traj_json)

        print(f"{label} ...", end=" ", flush=True)
        t0 = time.time()
        response = query_gemini(filled)
        elapsed  = int(time.time() - t0)

        if response.startswith("ERROR"):
            errors += 1
            print(f"ERROR ({elapsed}s): {response[:80]}")
        else:
            fname = save_result(cosmos_stem, cosmos_text, response)
            print(f"done ({elapsed}s)  → gemini/{fname}")

        time.sleep(3)  # brief pause between requests

    print("\n" + "=" * 60)
    print(f"Finished.  {total - errors}/{total} saved,  {errors} errors.")
    print(f"Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
