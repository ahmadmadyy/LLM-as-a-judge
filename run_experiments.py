#!/usr/bin/env python3
"""
Runs each prompt 3 times on each Cosmos model and saves outputs.
Output naming: {model}_{promptN}_{runN}.txt
"""

import os
import sys
import time
import json
import signal
import subprocess
import urllib.request
import urllib.error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = {
    "2b": "nvidia/Cosmos-Reason2-2B",
    "8b": "nvidia/Cosmos-Reason2-8B",
}

PROMPTS = {
    "prompt1": open(os.path.join(BASE_DIR, "prompt1.txt")).read().strip(),
    "prompt2": open(os.path.join(BASE_DIR, "prompt2.txt")).read().strip(),
    "prompt3": open(os.path.join(BASE_DIR, "prompt3.txt")).read().strip(),
}

SYSTEM_MSG = (
    "You are a robot task planner for a UR5e arm with a Robotiq 2F-85 gripper."
)

API_URL = "http://localhost:8000/v1/chat/completions"
MODELS_URL = "http://localhost:8000/v1/models"
TEMPERATURE = 0.7   # varied per run to get diverse outputs
MAX_TOKENS = 8192
STARTUP_TIMEOUT = 300   # seconds to wait for model to come up
POLL_INTERVAL = 10      # seconds between readiness polls


def is_model_ready():
    try:
        with urllib.request.urlopen(MODELS_URL, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def wait_for_model(timeout=STARTUP_TIMEOUT):
    print(f"  Waiting for model to be ready (up to {timeout}s)...")
    start = time.time()
    while time.time() - start < timeout:
        if is_model_ready():
            print(f"  Model is ready after {int(time.time()-start)}s.")
            return True
        time.sleep(POLL_INTERVAL)
        print(f"  Still waiting... ({int(time.time()-start)}s elapsed)")
    return False


def start_model(model_id):
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
    cmd = [
        "vllm", "serve", model_id,
        "--max-model-len", "16384",
        "--reasoning-parser", "qwen3",
        "--port", "8000",
        "--gpu-memory-utilization", "0.85",
    ]
    print(f"  Starting: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    return proc


def stop_model(proc):
    if proc and proc.poll() is None:
        print("  Stopping vllm server...")
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        print("  vllm server stopped.")


def query_model(model_id, prompt_text, run_num):
    # Slightly vary temperature per run for diverse outputs
    temp = round(TEMPERATURE + (run_num - 1) * 0.05, 2)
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

    content = data["choices"][0]["message"]["content"]
    # Include reasoning if present
    reasoning = data["choices"][0]["message"].get("reasoning_content", "")
    return reasoning, content


def save_output(model_key, prompt_key, run_num, reasoning, content):
    fname = f"{model_key}_{prompt_key}_run{run_num}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w") as f:
        if reasoning:
            f.write("=== REASONING ===\n")
            f.write(reasoning)
            f.write("\n\n")
        f.write("=== RESPONSE ===\n")
        f.write(content)
        f.write("\n")
    print(f"    Saved: outputs/{fname}")
    return fpath


def run_all_prompts(model_key, model_id):
    for prompt_key, prompt_text in PROMPTS.items():
        for run_num in range(1, 4):
            print(f"  [{model_key}] {prompt_key} run {run_num}/3 ...", end=" ", flush=True)
            try:
                reasoning, content = query_model(model_id, prompt_text, run_num)
                save_output(model_key, prompt_key, run_num, reasoning, content)
                print("done")
            except Exception as e:
                print(f"ERROR: {e}")
                # Save error so we know what happened
                err_fname = f"{model_key}_{prompt_key}_run{run_num}_ERROR.txt"
                with open(os.path.join(OUTPUT_DIR, err_fname), "w") as f:
                    f.write(str(e))


def main():
    for model_key, model_id in MODELS.items():
        print(f"\n{'='*60}")
        print(f"MODEL: {model_id}  ({model_key})")
        print('='*60)

        proc = start_model(model_id)
        try:
            if not wait_for_model():
                print("ERROR: Model did not start in time. Skipping.")
                stop_model(proc)
                continue
            run_all_prompts(model_key, model_id)
        finally:
            stop_model(proc)

        # Brief pause before starting next model
        if model_key != list(MODELS.keys())[-1]:
            print("Waiting 15s before starting next model...")
            time.sleep(15)

    print(f"\nAll done! Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
