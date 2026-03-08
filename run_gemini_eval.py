#!/usr/bin/env python3
"""
Evaluates all 18 cosmos outputs using Gemini.
eval_prompt_no_traj.txt is used as the prompt, with all context placeholders
and {cosmos_reasoning_text} filled in per file.
Output naming: gemini_{cosmosmodel}_prompt{N}_{cosmos_run}.txt
Total: 18 outputs
"""

import os
import json
import time
import urllib.request
import urllib.error

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUTS_DIR = os.path.join(BASE_DIR, "outputs_runs")
OUTPUT_DIR = os.path.join(BASE_DIR, "gemini")
EVAL_TMPL  = open(os.path.join(BASE_DIR, "eval_prompt_no_traj.txt")).read()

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


def build_prompt(prompt_key: str, cosmos_text: str) -> str:
    ctx = PROMPT_CONTEXT[prompt_key]
    return (
        EVAL_TMPL
        .replace("{task_description}",     ctx["task_description"])
        .replace("{object_name}",          ctx["object_name"])
        .replace("{pick_position}",        ctx["pick_position"])
        .replace("{place_position}",       ctx["place_position"])
        .replace("{robot_description}",    ctx["robot_description"])
        .replace("{cosmos_reasoning_text}", cosmos_text)
    )


def query_gemini(prompt: str, retries: int = 3) -> str:
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 4096},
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
            if e.code == 400:   # invalid key — no point retrying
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


def parse_filename(fname: str):
    stem = fname.replace(".txt", "")
    parts = stem.split("_")   # ['2b', 'prompt1', 'run2']
    return parts[0], parts[1], parts[2]


def save_result(cosmos_model: str, prompt_key: str, cosmos_run: str, response: str) -> str:
    fname = f"gemini_{cosmos_model}_{prompt_key}_{cosmos_run}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w") as f:
        f.write(f"Judge LLM    : {GEMINI_MODEL}\n")
        f.write(f"Cosmos model : {cosmos_model}\n")
        f.write(f"Prompt       : {prompt_key}\n")
        f.write(f"Cosmos run   : {cosmos_run}\n\n")
        f.write(response)
        f.write("\n")
    return fname


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cosmos_files = sorted(f for f in os.listdir(INPUTS_DIR) if f.endswith(".txt"))
    total  = len(cosmos_files)
    errors = 0

    print(f"Cosmos output files : {total}")
    print(f"Judge model         : {GEMINI_MODEL}")
    print(f"Eval runs per file  : 1")
    print(f"Total expected      : {total}")
    print()

    for i, fname in enumerate(cosmos_files, 1):
        cosmos_model, prompt_key, cosmos_run = parse_filename(fname)
        out_fname = f"gemini_{cosmos_model}_{prompt_key}_{cosmos_run}.txt"
        label = f"[{i:2d}/{total}] {cosmos_model} {prompt_key} {cosmos_run}"

        if os.path.exists(os.path.join(OUTPUT_DIR, out_fname)):
            print(f"{label} — SKIP (exists)")
            continue

        cosmos_text = open(os.path.join(INPUTS_DIR, fname)).read().strip()
        prompt = build_prompt(prompt_key, cosmos_text)

        print(f"{label} ...", end=" ", flush=True)
        t0 = time.time()
        response = query_gemini(prompt)
        elapsed = int(time.time() - t0)

        if response.startswith("ERROR"):
            errors += 1
            print(f"ERROR ({elapsed}s): {response[:80]}")
            with open(os.path.join(OUTPUT_DIR, out_fname.replace(".txt", "_ERROR.txt")), "w") as f:
                f.write(response)
        else:
            saved = save_result(cosmos_model, prompt_key, cosmos_run, response)
            print(f"done ({elapsed}s) → {saved}")

        time.sleep(5)

    print(f"\nFinished. {total - errors} saved, {errors} errors.")
    print(f"Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
