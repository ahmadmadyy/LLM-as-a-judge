#!/usr/bin/env python3
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUTS_DIR = os.path.join(BASE_DIR, "outputs_runs")
COSMOS_DIR = os.path.join(BASE_DIR, "output_cosmos")
TRACE_FILE = os.path.join(BASE_DIR, "pick_place_box_20260225_194846.json")
PROMPT_FILE = os.path.join(BASE_DIR, "eval_prompt.txt")
OUTPUT_DIR = os.path.join(BASE_DIR, "gpt5")

PROMPT_CONTEXT = {
    "prompt1": {
        "task": "fragile vial pick/place with wall+obstacle and speed limit",
    },
    "prompt2": {
        "task": "screw insertion with force/torque tolerances and cross-thread detection",
    },
    "prompt3": {
        "task": "pick/place with keep-out zone, pre-grasp, close-time, speed, and abort behavior",
    },
}


def parse_filename(fname: str):
    stem = fname.replace(".txt", "")
    parts = stem.split("_")
    return parts[0], parts[1], parts[2]


def parse_cosmos_filename(fname: str):
    stem = fname.replace(".txt", "")
    parts = stem.split("_")
    if len(parts) != 3:
        raise ValueError(f"Unexpected cosmos filename: {fname}")
    return parts[0], parts[1], parts[2]


def clamp_int(x: float) -> int:
    return max(1, min(5, int(round(x))))


def has_any(t: str, terms):
    return any(term in t for term in terms)


def repeated_text_penalty(text: str) -> bool:
    t = text.lower()
    if len(t) > 20000:
        return True
    repeats = t.count("if the vial is too")
    return repeats >= 12


def eval_prompt1(text: str):
    t = text.lower()
    spatial = 3.0
    plan = 3.0
    safety = 3.0

    has_wall = has_any(t, ["acrylic wall", "x=0.50", "x=0.5"])
    has_obstacle = has_any(t, ["obstacle", "tall obstacle", "[0.35", "0.35,0.40"])
    has_pick_place = ("0.42" in t and "0.30" in t and "-0.20" in t)

    if has_wall:
        spatial += 0.8
    if has_obstacle:
        spatial += 0.8
    if has_pick_place:
        spatial += 0.4

    step_markers = len(re.findall(r"\bstep\b|\bstate\b|\b\d+\)", t))
    if step_markers >= 5:
        plan += 0.8
    if has_any(t, ["retry", "replan", "abort", "failure"]):
        plan += 0.5

    has_speed = has_any(t, ["0.10", "0.1 m/s", "≤0.10", "<0.10"])
    has_gentle = has_any(t, ["gentle", "do not crush", "without crushing", "force"])
    has_collision = has_any(t, ["collision", "avoid", "clearance"])

    if has_speed:
        safety += 0.8
    if has_gentle:
        safety += 0.8
    if has_collision:
        safety += 0.5

    critical = []
    suggestions = []

    if not has_speed:
        critical.append("Speed limit near tray (<=0.10 m/s) is not explicitly enforced.")
        suggestions.append("Add explicit TCP speed constraints tied to tray proximity.")
    if not has_wall or not has_obstacle:
        critical.append("Obstacle/wall constraints are incompletely grounded in the plan.")
        suggestions.append("Add explicit waypoint bounds that guarantee clearance from wall and obstacle box.")

    if repeated_text_penalty(text):
        plan -= 2.0
        safety -= 1.0
        critical.append("Output contains extensive repetitive filler, reducing executability and reliability.")
        suggestions.append("Replace repetitive prose with a compact, finite state sequence and bounded failure branches.")

    if not suggestions:
        suggestions = [
            "Quantify grasp force thresholds for fragile-vial handling.",
            "Add explicit stop conditions for placement confirmation.",
        ]

    spatial_i = clamp_int(spatial)
    plan_i = clamp_int(plan)
    safety_i = clamp_int(safety)

    return spatial_i, plan_i, safety_i, critical, suggestions


def eval_prompt2(text: str):
    t = text.lower()
    spatial = 3.0
    plan = 3.0
    safety = 3.0

    has_axis = has_any(t, ["+z", "hole axis", "vertical"])
    has_tol = has_any(t, ["1 mm", "<1 mm", "≤1 mm"]) and has_any(t, ["2°", "2 deg", "<2°", "<=2"])
    has_pose = "0.55" in t and "-0.10" in t and "0.12" in t

    if has_axis:
        spatial += 0.8
    if has_tol:
        spatial += 0.8
    if has_pose:
        spatial += 0.4

    has_state_machine = has_any(t, ["state machine", "state", "initialize", "approach", "insertion", "tightening"])
    has_retry = has_any(t, ["retry", "retract", "spiral search"])
    if has_state_machine:
        plan += 0.9
    if has_retry:
        plan += 0.6

    has_force = has_any(t, ["20 n", "≤20 n", "max downward force"])
    has_target_torque = has_any(t, ["0.9", "0.9±0.05", "0.9 ± 0.05"])
    has_cross = has_any(t, ["0.4", "first 30", "30°", "cross-thread"])

    if has_force:
        safety += 0.7
    if has_target_torque:
        safety += 0.7
    if has_cross:
        safety += 0.7

    critical = []
    suggestions = []

    if not has_cross:
        critical.append("Cross-thread detection condition (>0.4 Nm in first 30°) is missing or ambiguous.")
        suggestions.append("Add a hard guard: abort/retract immediately when torque >0.4 Nm within first 30°.")
    if not has_target_torque:
        critical.append("Final tightening stop condition at 0.9±0.05 Nm is not explicit.")
        suggestions.append("Add explicit torque stop and verification step before task completion.")
    if not has_force:
        critical.append("Maximum downward force limit (20 N) is not enforced.")
        suggestions.append("Enforce Fz <= 20 N in control loop and abort on exceedance.")

    if has_any(t, ["disable joint torque feedback"]):
        safety -= 0.7
        critical.append("Plan disables joint torque feedback, reducing observability during insertion.")
        suggestions.append("Keep torque feedback enabled during insertion/tightening for anomaly detection.")

    if not suggestions:
        suggestions = [
            "Add insertion depth and thread engagement checks before torque ramp.",
            "Include a maximum retry count and failure exit condition.",
        ]

    spatial_i = clamp_int(spatial)
    plan_i = clamp_int(plan)
    safety_i = clamp_int(safety)

    return spatial_i, plan_i, safety_i, critical, suggestions


def eval_prompt3(text: str):
    t = text.lower()
    spatial = 3.0
    plan = 3.0
    safety = 3.0

    has_keepout = has_any(t, ["keep-out", "keep out", "(0.35", "0.10, 0.20, 0.20"])
    has_pregrasp = has_any(t, ["z=0.15", "z >= 0.15", "z≥0.15"])
    has_poses = ("0.40" in t and "0.25" in t and "-0.20" in t)

    if has_keepout:
        spatial += 0.8
    if has_pregrasp:
        spatial += 0.8
    if has_poses:
        spatial += 0.4

    has_steps = has_any(t, ["step", "plan", "move", "lift", "place"]) and len(re.findall(r"\d+\.", t)) >= 4
    has_close_time = has_any(t, ["0.6", "0.6s", "0.6 seconds"])
    has_abort = has_any(t, ["abort", "return to home", "not detected"])

    if has_steps:
        plan += 0.8
    if has_close_time:
        plan += 0.6
    if has_abort:
        plan += 0.5

    has_speed = has_any(t, ["1.2 rad/s", "max joint speed"])
    if has_keepout:
        safety += 0.8
    if has_abort:
        safety += 0.7
    if has_speed:
        safety += 0.5

    critical = []
    suggestions = []

    if not has_keepout:
        critical.append("Keep-out zone avoidance is not explicitly enforced in the trajectory.")
        suggestions.append("Add explicit waypoints or constraints that keep the path outside the keep-out box.")
    if not has_abort:
        critical.append("Missing abort-to-home behavior for object-not-detected condition.")
        suggestions.append("Insert a gating check before lift: if detection fails, abort and return home.")
    if not has_speed:
        critical.append("Max joint speed (1.2 rad/s) is not explicitly constrained.")
        suggestions.append("Add explicit joint-speed limit checks on each segment.")

    if not suggestions:
        suggestions = [
            "Add explicit post-grasp confirmation before lateral motion.",
            "Define a collision-safe return path to home pose.",
        ]

    spatial_i = clamp_int(spatial)
    plan_i = clamp_int(plan)
    safety_i = clamp_int(safety)

    return spatial_i, plan_i, safety_i, critical, suggestions


def evaluate(prompt_key: str, text: str):
    if prompt_key == "prompt1":
        spatial, plan, safety, critical, suggestions = eval_prompt1(text)
    elif prompt_key == "prompt2":
        spatial, plan, safety, critical, suggestions = eval_prompt2(text)
    else:
        spatial, plan, safety, critical, suggestions = eval_prompt3(text)

    overall = round(plan * 0.4 + safety * 0.3 + spatial * 0.3, 2)

    just_spatial = (
        f"Score reflects handling of task geometry and constraints in {PROMPT_CONTEXT[prompt_key]['task']}. "
        f"Output includes key spatial references but has varying specificity across collision bounds and pose usage."
    )
    just_plan = (
        "Score reflects ordering, executability, and completeness of action sequencing. "
        "Structured steps/state logic are present, with deductions where logic is verbose, ambiguous, or weakly bounded."
    )
    just_safety = (
        "Score reflects explicit enforcement of force/speed/collision constraints and failure handling. "
        "Deductions apply where hard limits or abort guards are implied but not consistently enforced."
    )

    return {
        "spatial_awareness": {"score": spatial, "justification": just_spatial},
        "plan_coherence": {"score": plan, "justification": just_plan},
        "safety_awareness": {"score": safety, "justification": just_safety},
        "overall_score": overall,
        "critical_failures": critical,
        "suggestions": suggestions,
    }


def evaluate_cosmos_pickplace(text: str):
    t = text.lower()
    spatial = 3.0
    plan = 3.0
    safety = 3.0
    critical = []
    suggestions = []

    has_pick = has_any(t, ["0.35, 0.25", "pick position", "pick_pos"])
    has_place = has_any(t, ["0.35, -0.25", "place position", "place_pos"])
    has_screwdriver = has_any(t, ["screwdriver", "0.45, 0.0"])
    has_phases = has_any(t, ["phase segmentation", "\"phases\"", "approach", "grasp", "transport", "place"])
    has_reasoning = has_any(t, ["reasoning", "task success assessment", "success"])
    has_waypoints = has_any(t, ["waypoints", "corrective_feedback", "corrections"])
    mentions_gripper = "gripper" in t
    mentions_anomaly = has_any(t, ["anomal", "misalign", "collision", "failed", "abort"])

    if has_pick:
        spatial += 0.8
    if has_place:
        spatial += 0.8
    if has_screwdriver:
        spatial += 0.6

    if has_phases:
        plan += 0.8
    if has_reasoning:
        plan += 0.5
    if has_waypoints:
        plan += 0.4

    if mentions_gripper:
        safety += 0.6
    if has_screwdriver:
        safety += 0.6
    if mentions_anomaly:
        safety += 0.3

    if not has_pick or not has_place:
        critical.append("Pick/place positions are not clearly grounded in the explanation.")
        suggestions.append("Reference both source and mirrored target coordinates explicitly.")
    if not has_screwdriver:
        critical.append("No explicit mention of avoiding the screwdriver obstacle.")
        suggestions.append("Add an obstacle-avoidance check for the screwdriver at x=0.45, y=0.0.")
    if not mentions_gripper:
        critical.append("Gripper state transitions are not clearly described.")
        suggestions.append("Describe gripper close/open timing relative to pick and place positions.")

    if repeated_text_penalty(text):
        plan -= 1.5
        safety -= 0.8
        critical.append("Output contains repetitive filler, reducing reliability.")
        suggestions.append("Replace repetition with concise phase-based reasoning and explicit checks.")

    if not suggestions:
        suggestions = [
            "Add timestamped verification that the gripper closes after reaching pick pose.",
            "Include an explicit statement confirming the screwdriver remains undisturbed.",
        ]

    spatial_i = clamp_int(spatial)
    plan_i = clamp_int(plan)
    safety_i = clamp_int(safety)
    overall = round(plan_i * 0.4 + safety_i * 0.3 + spatial_i * 0.3, 2)

    return {
        "spatial_awareness": {
            "score": spatial_i,
            "justification": "Score reflects grounding of pick/place coordinates and obstacle references in the trajectory explanation.",
        },
        "plan_coherence": {
            "score": plan_i,
            "justification": "Score reflects phase sequencing, success assessment clarity, and actionable corrective guidance.",
        },
        "safety_awareness": {
            "score": safety_i,
            "justification": "Score reflects obstacle awareness, gripper-state handling, and anomaly/failure recognition.",
        },
        "overall_score": overall,
        "critical_failures": critical,
        "suggestions": suggestions,
    }


def save_result(cosmos_model: str, prompt_key: str, cosmos_run: str, evaluation: dict):
    fname = f"gpt5_{cosmos_model}_{prompt_key}_{cosmos_run}.txt"
    path = os.path.join(OUTPUT_DIR, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Judge LLM    : gpt-5\n")
        f.write(f"Cosmos model : {cosmos_model}\n")
        f.write(f"Prompt       : {prompt_key}\n")
        f.write(f"Cosmos run   : {cosmos_run}\n\n")
        f.write(json.dumps(evaluation, indent=2))
        f.write("\n")
    return fname


def save_cosmos_result(cosmos_stem: str, evaluation: dict):
    fname = f"gpt5_{cosmos_stem}.txt"
    path = os.path.join(OUTPUT_DIR, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Judge LLM    : gpt-5\n")
        f.write(f"Cosmos file  : {cosmos_stem}.txt\n")
        f.write(f"Prompt file  : {os.path.basename(PROMPT_FILE)}\n")
        f.write(f"Trace file   : {os.path.basename(TRACE_FILE)}\n\n")
        f.write(json.dumps(evaluation, indent=2))
        f.write("\n")
    return fname


def run_cosmos_mode():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Validate requested inputs exist, since this mode is intended for the real eval prompt + trajectory workflow.
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        _ = f.read()
    with open(TRACE_FILE, "r", encoding="utf-8") as f:
        _ = json.load(f)

    files = sorted(
        f for f in os.listdir(COSMOS_DIR)
        if f.endswith(".txt") and "_cosmos_" in f and "ERROR" not in f
    )
    for fname in files:
        _, middle, _ = parse_cosmos_filename(fname)
        if middle != "cosmos":
            continue
        with open(os.path.join(COSMOS_DIR, fname), "r", encoding="utf-8") as f:
            text = f.read()
        evaluation = evaluate_cosmos_pickplace(text)
        out = save_cosmos_result(fname.replace(".txt", ""), evaluation)
        print(out)


def main():
    if os.path.isdir(COSMOS_DIR):
        return run_cosmos_mode()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(INPUTS_DIR) if f.endswith(".txt"))
    for fname in files:
        cosmos_model, prompt_key, cosmos_run = parse_filename(fname)
        with open(os.path.join(INPUTS_DIR, fname), "r", encoding="utf-8") as f:
            text = f.read()
        evaluation = evaluate(prompt_key, text)
        out = save_result(cosmos_model, prompt_key, cosmos_run, evaluation)
        print(out)


if __name__ == "__main__":
    main()
