# PawPal AI — Adaptive Virtual Dog-Care Scheduling

**Artificial Intelligence 2 | Sofya Tadevosyan | UFAR | 2026–2027**

PawPal is an interactive **educational simulation**, not a device that measures a real dog's health. It explores a discrete decision problem: how might a virtual assistant choose among feeding, walking, resting, and restocking while balancing simulated schedule indicators and a limited food supply?

This is an implementation of **exam Part I, official Topic 7 — Resource Management in a Simple Simulation** (policy evaluation, policy iteration, value iteration) and a **Part II AI assistant and workflow integration prototype**.

## Quick start (Ubuntu, VS Code)

```bash
cd ~/PawPal_Sofya
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m pawpal.experiments
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. You will see four tabs in the left sidebar:

1. **Care check-in** — enter owner-reported time since meal, walk log, whether the owner observes tiredness, and whether food is available; see the policy's recommendation.
2. **Interactive simulation** — press **Feed**, **Walk**, **Rest**, or **Restock**; inspect the state changes and rewards.
3. **RL experiments** — compare the fixed rule, policy iteration, and value iteration, with genuine saved charts.
4. **AI assistant & n8n** — generate a simple explanation of the policy action, optionally query a local LLM, optionally send a report to an external n8n webhook.

To rerun the algorithmic comparison alone, use `python -m pawpal.experiments`. All results are saved into `results/` and are deterministic with the specified seeds.

## The problem and MDP

The *simulated scheduling state* is `(meal_clock_bin, walk_due, owner_reports_tired, food_available)`:

- meal clock has three levels: recent, medium, overdue, derived from logged hours.
- each other variable is binary, giving **3 × 2 × 2 × 2 = 24 states**.
- actions: **Feed, Walk, Rest, Restock**.
- transitions include independent probabilistic advancement of time since meal and recurrence of the walk-due flag.
- reward penalizes overdue meals, walks remaining due, reported tiredness, action costs, and invalid actions. It is an invented *simulation score*, not a veterinary outcome.
- discount factor **γ = 0.92**.

The MDP transitions and reward function are defined entirely in `pawpal/mdp.py`. **The trained policy does not infer a dog's real hunger, happiness, or diagnosis.** It can only make scheduling recommendations under the rules built into the toy environment. Real feeding and exercise depend on veterinary guidance, individual needs, and owner judgment.

## Part I: experiments

Three policies are compared:

- **Fixed routine**: a simple manually written scheduling rule.
- **Policy iteration**: evaluate and improve a policy until stable.
- **Value iteration**: repeatedly apply the Bellman optimality update.

Results: **100 reproducible random seeds per policy**, **60 simulated steps per seed**. Higher mean reward (less negative) is better. These are *simulation statistics*.

| Policy | Mean reward / step | SD across seeds | Meal-overdue rate |
|---|---:|---:|---:|
| Fixed routine | -3.933 | 0.631 | 11.2% |
| Policy iteration | -3.359 | 0.458 | 7.3% |
| Value iteration | -3.359 | 0.458 | 7.3% |

Both optimization methods returned the **same best-action table for all 24 states**, and their state-value estimates agreed numerically.

![Reward comparison and convergence](results/comparison_and_convergence.png)

![Learned policy visualization](results/policy_visualization.png)

Data: [`experiment_summary.csv`](results/experiment_summary.csv), [`per_seed_results.csv`](results/per_seed_results.csv), [`policy_table.csv`](results/policy_table.csv), [`example_trajectory.csv`](results/example_trajectory.csv).

**Nuance:** The optimized policy reduces the simulated meal-overdue rate but has a *higher* rate of the walk-due flag than the fixed routine. It is optimizing the explicitly weighted total score, not every indicator individually. This is a useful defense discussion about reward design.

## Part II: LLM agent and automation

The owner enters observations. The policy chooses an action. A small assistant explains **that action** rather than selecting its own. A three-node n8n workflow is provided as an importable JSON file:

`Owner check-in → MDP state → optimized policy → assistant explanation → HTTP webhook → n8n validation/format → JSON report`

The system works without a paid LLM key using a basic deterministic explanation. To test local LLM explanations, install **Ollama**, download `qwen3:1.7b`, then select **Ask local Qwen3 via Ollama** in the app. This component requires the model to be running locally and is optional.

To test the Python HTTP integration *without* a cloud account:

```bash
python -m pawpal.webhook_smoketest
```

To use **actual n8n**:

1. Import `automation/PawPal_n8n_Workflow.json` into an n8n instance.
2. Click **Execute workflow** to start listening at its **test** webhook.
3. In the app's **AI assistant & n8n** tab, enter the test webhook URL from the n8n node (do not hardcode it into source).
4. Click **Generate care summary**, then **Send summary to n8n**.
5. Check for HTTP 200 and three successful workflow nodes. **This external workflow must be tested in your own n8n instance before claiming a completed n8n deployment.**

The JSON workflow file is provided, but no successful execution on n8n Cloud is claimed by the included experiments. A locally tested HTTP receiver is not equivalent to a deployed automation workflow.

## Files

```text
PawPal_Sofya/
  app.py                           interactive Streamlit application
  pawpal/mdp.py                   MDP + dynamic programming
  pawpal/experiments.py           genuine experiments and figures
  pawpal/assistant.py             deterministic or local LLM explanation, HTTP integration
  pawpal/webhook_smoketest.py     independent local HTTP integration test
  automation/PawPal_n8n_Workflow.json
  tests/test_pawpal.py            automated tests
  results/                       experimental CSV, plots, policy artifact
  REPORT.md                       technical narrative
  DEFENSE_GUIDE.md                talking points and common questions
  requirements.txt
```

## Scientific scope

All numbers in the simulator are artificial. The owner's observations are not sensor measurements. The model can demonstrate MDPs and dynamic programming, but it **must not** be used to make real-world animal-health decisions or represent estimated hunger/energy as medical facts.
