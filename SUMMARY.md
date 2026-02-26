# Cosmos Reasoning Evaluation — Summary

## Experiment Overview

This experiment evaluates **Cosmos Reason2** (a robotic manipulation reasoning model) on a real recorded pick-and-place task, using multiple LLM judges as automated evaluators.

The experiment has two stages:

---

### Stage 1 — Cosmos Reasoning Runs

Cosmos was queried against a recorded UR5e joint trajectory
(`pick_place_box_20260225_194846.json`, 1941 snapshots, 20.82 s) using
`cosmos.txt` as the prompt template.

| Dimension | Details |
|---|---|
| **Task** | Pick 50 mm green cube from (0.35, 0.25, 0.025) m, place at (0.35, −0.25, 0.025) m. Screwdriver at (0.45, 0.0) must not be disturbed. |
| **Robot** | UR5e 6-DOF arm + Robotiq 2F-85 gripper |
| **Cosmos models** | `2b` (Cosmos-Reason2-2B), `8b` (Cosmos-Reason2-8B) |
| **Runs per model** | 3 (temperatures 0.70 / 0.75 / 0.80) |
| **Total Cosmos outputs** | 6 (2 models × 3 runs) |
| **Saved to** | `output_cosmos/` |

---

### Stage 2 — LLM Judge Evaluations

Each of the 6 Cosmos outputs was evaluated by 4 judge LLMs (5 intended, but qwen was excluded — see note below) using `eval_prompt.txt` + the subsampled joint trajectory.

| Judge | Type | Runs per output | Total files | Saved to |
|---|---|---|---|---|
| `llama3` | Local (Ollama) | 1 | 6 | `output_explain/` |
| `mixtral` | Local (Ollama) | 1 | 6 | `output_explain/` |
| `qwen` | Local (Ollama) | 1 | 6 | `output_explain/` — **EXCLUDED** |
| `gemini-2.5-flash` | Cloud (Gemini API) | 1 | 6 | `gemini/` |
| `gpt-5` | Cloud (OpenAI API) | 1 | 6 | `gpt5/` |

> **Note on qwen:** All 6 qwen evaluation outputs were corrupted/garbled (sequences of `0, 1, 200000000, 0...`) and could not be parsed. They are excluded from all statistics below.

**Total valid evaluations: 24** (4 judges × 6 cosmos files)

**Eval rubric** (`eval_prompt.txt`, 1–5 scale per dimension):
- **A. Reasoning Quality:** Spatial Awareness · Plan Coherence · Safety Awareness
- **B. Trajectory Quality:** Goal Achievement · Efficiency · Smoothness
- **C. Reasoning–Trajectory Alignment:** Consistency

> GPT-5 scored only 3 dimensions (A. Reasoning Quality) and overall score.

---

## Results

### 1. Overall Scores by Judge

| Judge | Spatial | Coherence | Safety | Goal | Effic. | Smooth | Consist. | **Overall** |
|---|---|---|---|---|---|---|---|---|
| gpt-5 | 5.00 | 5.00 | 4.00 | — | — | — | — | **4.70** |
| mixtral | 4.67 | 4.83 | 4.50 | 4.50 | 4.17 | 4.83 | 4.50 | **4.54** |
| llama3 | 4.33 | 4.17 | 4.50 | 4.42 | 3.50 | 4.17 | 4.33 | **4.26** |
| gemini-2.5-flash | 2.50 | 2.83 | 1.67 | 2.00 | 2.50 | 4.33 | 1.67 | **2.32** |

**Key takeaway:** Gemini is by far the strictest judge (avg 2.32), flagging concrete failures the local models overlooked. GPT-5 is the most lenient among the frontier models (avg 4.70). Mixtral is the most lenient local judge (avg 4.54). Efficiency is consistently the weakest dimension across all judges.

---

### 2. Cosmos Model Size: 2b vs 8b

| Cosmos Model | Avg Overall (all judges) |
|---|---|
| `2b` | **3.67** |
| `8b` | **4.24** |

The 8b model scores **+0.57 higher** overall. The gap is most pronounced in trajectory-related dimensions:

| Dimension | 2b | 8b | Δ |
|---|---|---|---|
| Spatial Awareness | 4.08 | 4.17 | +0.09 |
| Plan Coherence | 3.96 | 4.46 | +0.50 |
| Safety Awareness | 3.38 | 3.96 | +0.58 |
| **Goal Achievement** | 3.00 | 4.28 | **+1.28** |
| **Efficiency** | 2.83 | 3.94 | **+1.11** |
| Smoothness | 4.22 | 4.67 | +0.45 |
| **Consistency** | 2.94 | 4.06 | **+1.12** |
| **Overall** | **3.67** | **4.24** | **+0.57** |

Goal Achievement, Efficiency, and Consistency show the largest 2b→8b improvements, suggesting the 8b model produces reasoning that more faithfully matches the actual recorded trajectory.

#### Judge × Cosmos Model Matrix

| Judge | 2b | 8b | Δ (8b−2b) |
|---|---|---|---|
| gpt-5 | 4.70 | 4.70 | 0.00 |
| mixtral | 4.19 | 4.90 | **+0.71** |
| llama3 | 3.99 | 4.53 | **+0.54** |
| gemini-2.5-flash | 1.81 | 2.82 | **+1.01** |

Gemini shows the largest quality gap between model sizes (+1.01), consistently awarding the 2b model very low scores on Consistency and Trajectory Quality, which the local models partially overlooked.

---

### 3. Frontier vs Local Judge Leniency

| Group | Spatial | Coherence | Safety | Goal | Effic. | Smooth | Consist. | **Overall** |
|---|---|---|---|---|---|---|---|---|
| Big frontier (gemini + gpt-5) | 3.75 | 3.92 | 2.83 | 2.00 | 2.50 | 4.33 | 1.67 | **3.51** |
| Small local (llama3 + mixtral) | 4.50 | 4.50 | 4.50 | 4.46 | 3.83 | 4.50 | 4.42 | **4.40** |
| **Δ (Big − Small)** | −0.75 | −0.58 | −1.67 | −2.46 | −1.33 | −0.17 | −2.75 | **−0.89** |

Local models score **+0.89 higher** on average. The largest gaps are in:
- **Consistency** (−2.75): Gemini and GPT-5 critically scrutinize whether the trajectory actually follows the stated plan; local models accept vague narrative alignment.
- **Goal Achievement** (−2.46): Frontier models check whether the final joint configuration geometrically reaches the target; local models rarely do this rigorously.
- **Safety Awareness** (−1.67): Gemini repeatedly flagged missing screwdriver-obstacle handling; local models accepted generic safety language.

**Smoothness** is the only dimension where scores converge (−0.17 gap): all judges agree the joint motion is relatively smooth.

---

### 4. Run-to-Run Consistency of Cosmos

| Model | Run 1 | Run 2 | Run 3 | Std Dev |
|---|---|---|---|---|
| 2b | 3.94 | 3.21 | 3.87 | **0.33** |
| 8b | 4.19 | 4.07 | 4.47 | **0.17** |

The 8b model is significantly more consistent across runs (std 0.17 vs 0.33). Run 2 of 2b shows a noticeable dip (3.21), suggesting 2b reasoning quality is more sensitive to temperature variation.

---

## Key Observations

1. **Gemini is the most critical and informative judge.** It consistently identified concrete technical failures — missing obstacle handling (screwdriver), gripper state contradictions, phase timing mismatches — that local models overlooked or forgave. Its low scores (avg 2.32) reflect real weaknesses rather than harshness bias.

2. **8b substantially outperforms 2b on trajectory-related reasoning.** Goal Achievement (+1.28), Consistency (+1.12), and Efficiency (+1.11) show the 8b model better interprets what actually happened in the joint data and produces more coherent plans.

3. **Local models (llama3, mixtral) are too lenient.** With averages of 4.26–4.54, they accept vague or internally contradicted reasoning. Mixtral in particular gives near-perfect Coherence scores (4.83) despite contradictions flagged by Gemini.

4. **qwen is unreliable in this setup.** All 6 evaluations produced corrupted output. Likely cause: the long context (cosmos output + trajectory JSON + eval template) exceeded qwen's effective context window, causing token repetition/corruption.

5. **Efficiency is the weakest trajectory dimension.** Across judges that scored it, 2b averages 2.83 and 8b 3.94 — both below any other dimension. The trajectory has unnecessary reversals and long approach phases that critics identify as inefficient.

6. **Smoothness is universally high (4.22–4.83).** All judges agree the UR5e's actual joint motion is smooth. This validates the MoveIt2 motion planning quality but also shows it's not a discriminating dimension for evaluating reasoning quality.

---

## Files and Directories

| Path | Contents |
|---|---|
| `output_cosmos/` | 6 raw Cosmos reasoning outputs (`{2b,8b}_cosmos_run{1,2,3}.txt`) |
| `output_explain/` | 18 evaluations by llama3, mixtral, qwen (6 each; qwen excluded from analysis) |
| `gemini/` | 6 evaluations by gemini-2.5-flash |
| `gpt5/` | 6 evaluations by gpt-5 |
| `pick_place_box_20260225_194846.json` | Recorded joint trajectory (1941 snapshots, 20.82 s) |
| `analyze_results.py` | Parses all outputs and computes statistics |
| `run_cosmos_pick_place.py` | Cosmos runner (--model 2b or 8b, 3 runs each) |
| `run_ollama_evals.py` | Ollama eval runner (llama3, qwen, mixtral) |
| `run_gemini_evals.py` | Gemini eval runner |
