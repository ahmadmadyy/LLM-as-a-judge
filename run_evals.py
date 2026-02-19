#!/usr/bin/env python3
"""
Evaluates cosmos outputs using ollama LLM judges.
Each LLM evaluates each cosmos output file 3 times.
Output naming: {llm}_{cosmosmodel}_prompt{N}_run{cosmos_run}_eval{eval_run}.txt
Total: 3 LLMs × 18 cosmos files × 3 eval runs = 162 files
"""

import os
import json
import time
import urllib.request
import urllib.error

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUTS_DIR  = os.path.join(BASE_DIR, "outputs_runs")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs_explain")
EVAL_PROMPT = open(os.path.join(BASE_DIR, "eval_prompt_no_traj.txt")).read()

os.makedirs(OUTPUT_DIR, exist_ok=True)

JUDGE_MODELS = ["llama3", "mixtral", "qwen"]

OLLAMA_URL = "http://localhost:11434/api/generate"

# Static context per prompt (derived from the prompt files)
PROMPT_CONTEXT = {
    "prompt1": {
        "task_description": (
            "Pick a fragile glass vial from a cluttered tray and place it into a foam slot. "
            "There is a vertical acrylic wall at x=0.50 m and a tall obstacle box at "
            "x in [0.35,0.40], y in [0.10,0.20], z in [0.00,0.25]. "
            "Approach must be top-down (-z), TCP speed ≤0.10 m/s near tray."
        ),
        "object_name":       "fragile glass vial",
        "pick_position":     "(0.42, 0.16, 0.03) m, yaw=35°",
        "place_position":    "(0.30, -0.20, 0.08) m, yaw=0°",
        "robot_description": "UR5e 6-DOF arm with Robotiq 2F-85 parallel gripper",
    },
    "prompt2": {
        "task_description": (
            "Insert an M4 screw into a threaded hole and tighten to 0.9 Nm using a screwdriver bit. "
            "Hole axis is vertical (+z of hole frame). Tolerances: lateral ≤1 mm, angular ≤2°. "
            "Max downward force 20 N. Stop rotation at 0.9±0.05 Nm. "
            "Cross-thread detection: torque >0.4 Nm within first 30° of rotation."
        ),
        "object_name":       "M4 screw (pre-loaded on tool bit)",
        "pick_position":     "N/A — screw is pre-loaded on the tool",
        "place_position":    "(0.55, -0.10, 0.12) m, hole axis vertical",
        "robot_description": "UR5e 6-DOF arm with screwdriver bit mounted on gripper",
    },
    "prompt3": {
        "task_description": (
            "Pick an object and place it while avoiding a keep-out zone (box centered at "
            "(0.35, 0.00, 0.10), size (0.10, 0.20, 0.20) m). "
            "Pre-grasp height ≥ z=0.15 m. Gripper must close for 0.6 s before lifting. "
            "Max joint speed 1.2 rad/s. Abort to home if object not detected."
        ),
        "object_name":       "unspecified pick object",
        "pick_position":     "(0.40, 0.10, 0.05) m",
        "place_position":    "(0.25, -0.20, 0.10) m",
        "robot_description": "UR5e 6-DOF arm with Robotiq 2F-85 parallel gripper",
    },
}


def fill_template(template: str, ctx: dict, cosmos_text: str) -> str:
    return (
        template
        .replace("{task_description}",    ctx["task_description"])
        .replace("{object_name}",          ctx["object_name"])
        .replace("{pick_position}",        ctx["pick_position"])
        .replace("{place_position}",       ctx["place_position"])
        .replace("{robot_description}",    ctx["robot_description"])
        .replace("{cosmos_reasoning_text}", cosmos_text)
        .replace("{joint_trajectory_json}",
                 "Not available — cosmos output is a text-based plan only. "
                 "Evaluate Trajectory Quality dimensions based on the described waypoints.")
    )


def query_ollama(model: str, prompt: str, retries: int = 3) -> str:
    payload = json.dumps({
        "model":  model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7},
    }).encode("utf-8")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read())
            return data.get("response", "").strip()
        except Exception as e:
            print(f"      attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(5)
    return f"ERROR after {retries} attempts"


def parse_filename(fname: str):
    """
    Parse '2b_prompt1_run2.txt' → (cosmos_model='2b', prompt_key='prompt1', run='run2')
    """
    stem = fname.replace(".txt", "")
    parts = stem.split("_")   # ['2b', 'prompt1', 'run2']
    return parts[0], parts[1], parts[2]


def already_done(llm: str, cosmos_model: str, prompt_key: str, cosmos_run: str, eval_run: int) -> bool:
    fname = f"{llm}_{cosmos_model}_{prompt_key}_{cosmos_run}_eval{eval_run}.txt"
    return os.path.exists(os.path.join(OUTPUT_DIR, fname))


def save_result(llm: str, cosmos_model: str, prompt_key: str,
                cosmos_run: str, eval_run: int, response: str):
    fname = f"{llm}_{cosmos_model}_{prompt_key}_{cosmos_run}_eval{eval_run}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w") as f:
        f.write(f"=== EVAL METADATA ===\n")
        f.write(f"Judge LLM    : {llm}\n")
        f.write(f"Cosmos model : {cosmos_model}\n")
        f.write(f"Prompt       : {prompt_key}\n")
        f.write(f"Cosmos run   : {cosmos_run}\n")
        f.write(f"Eval run     : {eval_run}\n\n")
        f.write(f"=== EVALUATION ===\n")
        f.write(response)
        f.write("\n")
    return fname


def main():
    cosmos_files = sorted(f for f in os.listdir(INPUTS_DIR) if f.endswith(".txt"))
    total  = len(cosmos_files) * len(JUDGE_MODELS) * 3
    done   = 0
    errors = 0

    print(f"Cosmos output files : {len(cosmos_files)}")
    print(f"Judge models        : {JUDGE_MODELS}")
    print(f"Eval runs per combo : 3")
    print(f"Total expected      : {total}")
    print()

    for cosmos_fname in cosmos_files:
        cosmos_model, prompt_key, cosmos_run = parse_filename(cosmos_fname)
        cosmos_text = open(os.path.join(INPUTS_DIR, cosmos_fname)).read().strip()
        ctx = PROMPT_CONTEXT[prompt_key]
        filled_prompt = fill_template(EVAL_PROMPT, ctx, cosmos_text)

        for llm in JUDGE_MODELS:
            for eval_run in range(1, 4):
                done += 1
                label = f"[{done:3d}/{total}] {llm:8s} | {cosmos_model} {prompt_key} {cosmos_run} eval{eval_run}"

                if already_done(llm, cosmos_model, prompt_key, cosmos_run, eval_run):
                    print(f"{label} — SKIP (exists)")
                    continue

                print(f"{label} ...", end=" ", flush=True)
                t0 = time.time()
                response = query_ollama(llm, filled_prompt)
                elapsed  = int(time.time() - t0)

                if response.startswith("ERROR"):
                    errors += 1
                    print(f"ERROR ({elapsed}s)")
                else:
                    fname = save_result(llm, cosmos_model, prompt_key, cosmos_run, eval_run, response)
                    print(f"done ({elapsed}s) → {fname}")

    print(f"\nFinished. {total - errors} saved, {errors} errors.")
    print(f"Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
