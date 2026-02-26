#!/usr/bin/env python3
"""
Runs cosmos.txt 3 times against the pick_place_box_20260225_194846.json trace
and saves each response to output_cosmos/{model_key}_cosmos_run{N}.txt.

The cosmos.txt template placeholders are filled with:
  - Actual robot/task metadata (UR5e + Robotiq 2F-85, 50 mm box pick-and-place)
  - A subsampled joint trajectory extracted from the recorded JSON trace

Usage:
  python3 "Cosmos Experiments/run_cosmos_pick_place.py" --model 2b
  python3 "Cosmos Experiments/run_cosmos_pick_place.py" --model 8b
"""

import argparse
import json
import os
import time
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
TRACE_FILE = os.path.join(BASE_DIR, "pick_place_box_20260225_194846.json")
PROMPT_FILE = os.path.join(BASE_DIR, "cosmos.txt")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output_cosmos")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Cosmos API settings
# ---------------------------------------------------------------------------
API_URL    = "http://localhost:8000/v1/chat/completions"
MAX_TOKENS = 4096
BASE_TEMP  = 0.7   # temperature is slightly varied per run

MODELS = {
    "2b": "nvidia/Cosmos-Reason2-2B",
    "8b": "nvidia/Cosmos-Reason2-8B",
}

SYSTEM_MSG = (
    "You are a robotic manipulation reasoning model. Analyse the provided "
    "joint trajectory and respond exactly as instructed."
)

# ---------------------------------------------------------------------------
# Task / robot metadata used to fill cosmos.txt placeholders
# ---------------------------------------------------------------------------
ROBOT_DESCRIPTION = "UR5e 6-DOF collaborative robot arm"
JOINT_NAMES       = (
    '["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", '
    '"wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]'
)
JOINT_LIMITS      = (
    "All joints ±2π rad (360°); "
    "shoulder_pan / wrist_3 continuous. "
    "Max velocity 3.14 rad/s."
)
GRIPPER_TYPE      = (
    "Robotiq 2F-85 parallel gripper — "
    "0.0 rad = fully open (85 mm gap), 0.79 rad = fully closed (0 mm gap). "
    "Represented in trajectory by rq_robotiq_85_left_knuckle_joint."
)
NATURAL_LANGUAGE_TASK = (
    "Pick up the small 50 mm cube from the table at x=0.35 m, y=0.25 m "
    "and place it at x=0.35 m, y=−0.25 m (mirrored across the robot centreline)."
)
OBJECT_NAME       = "small_box (50 mm cube, green)"
PICK_POSITION     = "[0.35, 0.25, 0.025]"
PICK_ORIENTATION  = "upright, no rotation (quaternion w=1.0)"
PLACE_POSITION    = "[0.35, -0.25, 0.025]"
PLACE_ORIENTATION = "upright, no rotation (quaternion w=1.0)"
SCENE_CONTEXT     = (
    "Flat table surface at z=0 m. "
    "Screwdriver (cylinder, diameter 24 mm, height 180 mm) standing at x=0.45, y=0.0 — "
    "not involved in this task but present as an obstacle. "
    "Ground-plane collision object below z=0."
)

# Joints to include in the trajectory sent to the model (arm + gripper)
ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
GRIPPER_JOINT = "rq_robotiq_85_left_knuckle_joint"


# ---------------------------------------------------------------------------
# Trajectory helpers
# ---------------------------------------------------------------------------

def load_trace(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def subsample_trajectory(trace: dict, max_rows: int = 60) -> str:
    """Return a compact JSON string of the subsampled arm+gripper trajectory.

    Each row: {"t": <elapsed_sec>, "arm": {joint: value, ...}, "gripper": value}
    Only ARM_JOINTS and the gripper knuckle joint are included.
    """
    snapshots = trace["snapshots"]
    if not snapshots:
        return "[]"

    t0 = snapshots[0]["timestamp"]
    step = max(1, len(snapshots) // max_rows)

    rows = []
    for i in range(0, len(snapshots), step):
        s = snapshots[i]
        name_to_pos = dict(zip(s["joint_names"], s["positions"]))
        arm = {j: round(name_to_pos[j], 4) for j in ARM_JOINTS if j in name_to_pos}
        gripper = round(name_to_pos.get(GRIPPER_JOINT, 0.0), 4)
        rows.append({
            "t": round(s["timestamp"] - t0, 3),
            "arm": arm,
            "gripper": gripper,
        })

    return json.dumps(rows, indent=2)


def build_prompt(template: str, trajectory_json: str) -> str:
    """Fill all placeholders in the cosmos.txt template."""
    return (
        template
        .replace("{robot_description}",    ROBOT_DESCRIPTION)
        .replace("{joint_names}",           JOINT_NAMES)
        .replace("{joint_limits}",          JOINT_LIMITS)
        .replace("{gripper_type}",          GRIPPER_TYPE)
        .replace("{natural_language_task}", NATURAL_LANGUAGE_TASK)
        .replace("{object_name}",           OBJECT_NAME)
        .replace("{pick_position}",         PICK_POSITION)
        .replace("{pick_orientation}",      PICK_ORIENTATION)
        .replace("{place_position}",        PLACE_POSITION)
        .replace("{place_orientation}",     PLACE_ORIENTATION)
        .replace("{scene_context}",         SCENE_CONTEXT)
        .replace("{joint_trajectory_json}", trajectory_json)
    )


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def is_model_ready() -> bool:
    try:
        with urllib.request.urlopen(
            "http://localhost:8000/v1/models", timeout=5
        ) as r:
            return r.status == 200
    except Exception:
        return False


def query_cosmos(model_id: str, prompt_text: str, run_num: int) -> tuple[str, str]:
    """POST to Cosmos and return (reasoning, content)."""
    temp = round(BASE_TEMP + (run_num - 1) * 0.05, 2)   # 0.70, 0.75, 0.80
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt_text},
        ],
        "temperature": temp,
        "max_tokens": MAX_TOKENS,
    }).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())

    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning_content", "")
    content   = msg.get("content", "")
    return reasoning, content


def save_output(model_key: str, run_num: int, reasoning: str, content: str) -> str:
    fname = f"{model_key}_cosmos_run{run_num}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w") as f:
        if reasoning:
            f.write("=== REASONING ===\n")
            f.write(reasoning)
            f.write("\n\n")
        f.write("=== RESPONSE ===\n")
        f.write(content)
        f.write("\n")
    return fpath


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run cosmos.txt against the pick-place trace.")
    parser.add_argument(
        "--model", choices=["2b", "8b"], required=True,
        help="Which Cosmos model to query (must match the running vLLM server)."
    )
    args = parser.parse_args()

    model_key = args.model
    model_id  = MODELS[model_key]

    # Check server
    if not is_model_ready():
        print("ERROR: Cosmos vLLM server is not reachable at localhost:8000.")
        print(f"Start the {model_key.upper()} server with:")
        print(f"  export PATH=\"$HOME/.local/bin:$PATH\"")
        print(f"  vllm serve {model_id} --max-model-len 16384 "
              "--reasoning-parser qwen3 --port 8000 --gpu-memory-utilization 0.85")
        return

    # Load trace and template
    print(f"Loading trace:  {TRACE_FILE}")
    trace = load_trace(TRACE_FILE)
    print(f"  {trace['num_snapshots']} snapshots, {trace['duration_sec']:.2f} s")

    print(f"Loading prompt: {PROMPT_FILE}")
    with open(PROMPT_FILE) as f:
        template = f.read()

    trajectory_json = subsample_trajectory(trace, max_rows=60)
    prompt = build_prompt(template, trajectory_json)

    print(f"\nModel:      {model_id}  ({model_key})")
    print(f"Runs:       3")
    print(f"Output dir: {OUTPUT_DIR}")
    print("=" * 60)

    for run_num in range(1, 4):
        temp = round(BASE_TEMP + (run_num - 1) * 0.05, 2)
        print(f"\n[Run {run_num}/3]  temperature={temp}  ...", end=" ", flush=True)
        t0 = time.monotonic()
        try:
            reasoning, content = query_cosmos(model_id, prompt, run_num)
            elapsed = time.monotonic() - t0
            save_output(model_key, run_num, reasoning, content)
            print(f"done  ({elapsed:.1f} s)")
            print(f"  → saved to output_cosmos/{model_key}_cosmos_run{run_num}.txt")
        except Exception as e:
            elapsed = time.monotonic() - t0
            print(f"ERROR ({elapsed:.1f} s): {e}")
            err_path = os.path.join(OUTPUT_DIR, f"{model_key}_cosmos_run{run_num}_ERROR.txt")
            with open(err_path, "w") as f:
                f.write(str(e))
            print(f"  → error saved to output_cosmos/{model_key}_cosmos_run{run_num}_ERROR.txt")

    print("\n" + "=" * 60)
    print(f"Done. Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
