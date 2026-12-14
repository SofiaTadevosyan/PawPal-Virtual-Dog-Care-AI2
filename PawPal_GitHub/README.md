# PawPal AI — Adaptive Virtual Dog-Care Scheduling

**Artificial Intelligence 2 | Sofya Tadevosyan | UFAR | 2026–2027**

PawPal is an interactive **educational simulation**, not a system that measures a real dog's health. It studies a simplified sequential decision problem: how a virtual assistant chooses between feeding, walking, resting, and restocking given owner-entered observations and a simulated food supply.

**Course scope:** Part I, official Topic 7 — *Resource Management in a Simple Simulation* (policy evaluation, policy iteration, and value iteration); Part II — AI explanation and automated reporting.

## Quick start (macOS / Terminal)

```bash
cd ~/PawPal_Sofya
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m pawpal.experiments
python3 -m streamlit run app.py
```

If you downloaded this repository, work from its **`PawPal_GitHub/`** directory instead of `~/PawPal_Sofya`.

Open the address printed by Streamlit, normally `http://localhost:8501`. The dashboard has four sections:

1. **Care check-in:** enter observations and display the policy's recommended action.
2. **Interactive simulation:** try Feed, Walk, Rest, and Restock and inspect simulated state changes and rewards.
3. **RL experiments:** inspect the baseline, optimized policies, tables, and saved plots.
4. **AI assistant & n8n:** optionally generate a Groq explanation and send a care summary to the n8n webhook.

To regenerate the Part I experiment outputs, run `python3 -m pawpal.experiments`. These results are deterministic for the recorded seeds.

## Part I — Model and experiments

The state is `(meal_clock_bin, walk_due, owner_reports_tired, food_available)`. The meal clock has three categories (recent, medium, overdue); the other three variables are binary, giving **3 × 2 × 2 × 2 = 24 states**. The four actions are **Feed, Walk, Rest, Restock**.

`pawpal/mdp.py` defines the transition model and reward function. Transitions are stochastic; the reward penalizes action costs, unavailable actions, and unfavorable simulated schedule indicators. The discount factor is **γ = 0.92**.

The methods evaluated are a manually written fixed-rule baseline, policy iteration, and value iteration. Each policy was evaluated over **100 random seeds**, with **60 simulated steps per seed**.

| Policy | Mean reward per step | SD across seeds | Meal-overdue rate |
|---|---:|---:|---:|
| Fixed routine | −3.933 | 0.631 | 11.2% |
| Policy iteration | −3.359 | 0.458 | 7.3% |
| Value iteration | −3.359 | 0.458 | 7.3% |

Higher reward (less negative) is better. The two optimization algorithms agreed on the selected action for all **24 states**; their computed state values also agreed numerically. This is an optimization of the *defined simulation reward*, not proof of better real-world dog care. In particular, the optimized policy has a higher walk-due frequency than the baseline even while improving the overall simulated reward.

![Recorded comparison and convergence](results/comparison_and_convergence.png)

![Recorded policy visualization](results/policy_visualization.png)

Supporting outputs: [`experiment_summary.csv`](results/experiment_summary.csv), [`per_seed_results.csv`](results/per_seed_results.csv), [`policy_table.csv`](results/policy_table.csv), and [`example_trajectory.csv`](results/example_trajectory.csv). The trained policy data is stored in `results/trained_policies.npz`.

## Part II — Groq AI explanation and n8n reporting

The policy chooses the action. The language model **only explains that existing decision**; it does not change the action or diagnose the animal.

The final tested assistant uses Groq's hosted **`openai/gpt-oss-20b`** model. The app also supports a deterministic explanation when Groq is not selected. No local LLM installation is required for the Groq integration.

To enable Groq, set the API key in your **Mac Terminal** before launching Streamlit. For the default zsh shell:

```bash
cd ~/PawPal_Sofya
source .venv/bin/activate
read -s "GROQ_API_KEY?Paste your Groq API key: "
echo
export GROQ_API_KEY
python3 -m streamlit run app.py
```

When running from a repository clone, replace `~/PawPal_Sofya` with the location of `PawPal_GitHub/`. **Never commit API keys, `.env` files, or credentials to GitHub.** An API account and available quota are required for Groq requests.

The integrated workflow is:

`Owner-entered observations → 24-state MDP → optimized policy action → Groq explanation → HTTPS POST → n8n validation/formatting → JSON response`

The n8n workflow definition is in [`automation/PawPal_n8n_Workflow.json`](automation/PawPal_n8n_Workflow.json). Its three nodes are **Receive care summary → Validate and format → Return care report**.

To test the complete workflow:

1. Import the JSON workflow into your own n8n instance.
2. Open the webhook node, copy its **Test URL**, and activate **Listen for test event** in n8n.
3. Open **4 · AI assistant & n8n** in PawPal; enable **Ask Groq AI online**, paste the webhook URL, and click **Generate care summary**.
4. Click **Send summary to n8n** and check the returned HTTP status and response.
5. Check the execution view in n8n for successful completion of all three nodes. Test webhooks work only while their test listener is active; published workflows use production URLs.

**Verified demonstration — 12 December 2026:** For the owner-entered scenario used in the final test, the optimized policy recommended **Feed**, Groq generated an explanation (`Explanation source: groq`), and the n8n Cloud workflow returned **HTTP 200** with **`"accepted": true`**. This demonstrates successful communication for that run; it does not validate veterinary suitability.

A separate local HTTP smoke test is available:

```bash
python3 -m pawpal.webhook_smoketest
```

This local test does **not** substitute for the completed n8n Cloud integration test.

## Files

```text
PawPal_GitHub/
├── app.py                           Streamlit dashboard
├── pawpal/
│   ├── mdp.py                       State model and dynamic programming
│   ├── experiments.py               Reproducible experiments and plots
│   ├── assistant.py                 Template/Groq explanations and webhook client
│   └── webhook_smoketest.py         Independent local HTTP test
├── notebooks/PawPal_RL_Study.ipynb RL study notebook
├── automation/PawPal_n8n_Workflow.json
├── results/                        Recorded CSVs, plots, trained policies
├── tests/test_pawpal.py
├── REPORT.md                        Technical report draft
├── DEFENSE_GUIDE.md                 Defense notes
└── requirements.txt
```

## Scope and limitations

All values in the simulator are artificial, and all observations are supplied by a person. Neither the MDP nor the LLM measures real hunger, well-being, or medical conditions. The software is intended to demonstrate finite MDPs, dynamic programming, constrained LLM explanations, and HTTP workflow integration; it is **not veterinary advice**.
