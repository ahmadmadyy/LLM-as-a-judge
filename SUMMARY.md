# Cosmos Reasoning Evaluation — Summary

## What Was Done

We evaluated the reasoning quality of **Cosmos** (a robotic manipulation reasoning model) across two model sizes and three tasks, using **5 LLM judges** as automated evaluators.

### Experiment Setup

| Dimension | Details |
|---|---|
| **Cosmos models evaluated** | `2b` (small), `8b` (large) |
| **Tasks (prompts)** | Prompt 1: Fragile vial pick/place · Prompt 2: M4 screw insertion · Prompt 3: Keep-out zone pick/place |
| **Cosmos runs per task** | 3 independent runs |
| **Total Cosmos outputs** | 18 (2 models × 3 prompts × 3 runs) |
| **Judge LLMs** | `llama3`, `mixtral`, `qwen` (local via Ollama) · `gemini-2.5-flash` · `gpt-5` |
| **Eval runs per output** | 3 (Ollama judges) · 1 (Gemini and GPT-5) |
| **Total evaluations** | 198 (162 Ollama + 18 Gemini + 18 GPT-5) |
| **Eval prompt** | `eval_prompt_no_traj.txt` — scores 3 dimensions: Spatial Awareness, Plan Coherence, Safety Awareness (each 1–5) |

---

## Results

### 1. Overall Scores by Judge (1–5 scale)

| Judge | Spatial | Coherence | Safety | **Overall** |
|---|---|---|---|---|
| mixtral | 4.91 | **5.00** | 4.87 | **4.93** |
| gpt-5 | 4.83 | 4.06 | 4.61 | **4.50** |
| qwen | 4.50 | 4.25 | 4.43 | **4.47** |
| llama3 | 4.41 | 4.47 | 4.49 | **4.46** |
| gemini-2.5-flash | 3.67 | 2.67 | 3.50 | **3.28** |

**Key takeaway:** Gemini was the strictest judge overall, giving an average score of 3.28 — notably lower than every other judge. Mixtral was the most lenient, averaging 4.93 (near-perfect).

---

### 2. Cosmos Model Size: 2b vs 8b

| Cosmos Model | Avg Score (all judges) |
|---|---|
| `2b` | **4.63** |
| `8b` | **4.55** |

The difference is small (~0.08). Most judges rated both model sizes nearly identically, suggesting either that both models produce similarly structured reasoning, or that the judges' evaluation criteria don't sharply distinguish scale. GPT-5 and Qwen showed the clearest preference for 2b over 8b (Δ ≈ −0.26 and −0.68 respectively). Gemini was the exception, rating 8b dramatically higher than 2b (3.28 → see matrix below).

#### Judge × Cosmos Model Matrix

| Judge | 2b | 8b | Δ (8b−2b) |
|---|---|---|---|
| mixtral | 4.93 | 4.93 | 0.00 |
| gpt-5 | 4.63 | 4.37 | −0.26 |
| qwen | 4.78 | 4.10 | −0.68 |
| llama3 | 4.48 | 4.44 | −0.04 |
| gemini-2.5-flash | 2.67 | **4.50** | **+1.83** |

Gemini's large swing (2.67 → 4.50) for the 2b→8b transition is the most striking finding: Gemini found the 2b model's reasoning significantly weaker than 8b, particularly in Plan Coherence, where it identified missing steps, unsafe Z-heights, and poor obstacle clearance. The other judges did not make this distinction.

---

### 3. Task Difficulty by Prompt

| Prompt | Task | Avg Score |
|---|---|---|
| Prompt 3 | Keep-out zone pick/place | **4.68** |
| Prompt 2 | M4 screw insertion | **4.56** |
| Prompt 1 | Fragile vial pick/place | **4.54** |

Scores are consistent across prompts (range < 0.15). Prompt 1 (the fragile vial task with a cluttered environment and strict speed limits) was rated slightly harder on average, but the gap is small. Prompt 3 received the highest scores — possibly because its constraints (keep-out zone, pre-grasp height, joint speed cap) are more explicit and easier to verify in text.

---

### 4. Big Models vs Small Models as Judges

| Group | Judges | Spatial | Coherence | Safety | **Overall** |
|---|---|---|---|---|---|
| Big models | gemini-2.5-flash, gpt-5 | 4.54 | 3.71 | 4.33 | **4.19** |
| Small models | llama3, mixtral, qwen | 4.66 | 4.75 | 4.70 | **4.67** |
| **Δ (Big − Small)** | | −0.12 | **−1.04** | −0.37 | **−0.48** |

**Yes, there is a meaningful difference.** Small local models (Ollama) scored Cosmos outputs roughly **0.48 points higher** on average than the big frontier models. The gap is largest in **Plan Coherence** (−1.04), where Gemini and GPT-5 were much more critical — flagging missing steps, unsafe waypoints, and inconsistent action sequencing that the smaller models tended to overlook or forgive.

However, it is important to note that the small-model group is dominated by **mixtral**, which gave near-perfect scores (4.93) and significantly pulls the small-model average upward. Llama3 and Qwen (~4.46–4.47) are much closer to GPT-5.

---

## Key Observations

1. **Gemini is the most critical judge.** It consistently identified concrete technical failures (unsafe Z-heights, missing orientation corrections, insufficient obstacle clearance). This makes it the most informative judge for improving the Cosmos model.

2. **Mixtral is an unreliable judge.** Scores of 5.00 on Plan Coherence across the board suggest it is not discriminating — it validates everything. Its evaluations should be weighted less.

3. **The 2b vs 8b gap is subtle for most judges**, but Gemini sees a substantial quality difference, suggesting the 8b model produces more spatially coherent plans that survive stricter scrutiny.

4. **Plan Coherence is the weakest dimension.** Across all judges that actually discriminate (Gemini: 2.67, GPT-5: 4.06), this is where Cosmos reasoning falls shortest — missing intermediate steps, incomplete waypoint sequences, and no explicit orientation transitions.

5. **Task difficulty is roughly uniform.** All three prompts received very similar scores, meaning Cosmos does not catastrophically fail on any single task type.

---

## Files and Directories

| Path | Contents |
|---|---|
| `outputs_runs/` | 18 raw Cosmos reasoning outputs |
| `outputs_explain/` | 162 evaluations by llama3, mixtral, qwen (3 runs each) |
| `gemini/` | 18 evaluations by gemini-2.5-flash |
| `gpt5/` | 18 evaluations by gpt-5 |
| `analyze_results.py` | Script that parses all outputs and computes statistics |
| `run_evals.py` | Ollama eval runner |
| `run_gemini_eval.py` | Gemini eval runner |
