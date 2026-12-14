# PawPal AI: Adaptive Virtual Dog-Care Scheduling and an AI Assistant

**Student:** Sofya Tadevosyan  
**Course:** Artificial Intelligence 2, UFAR  
**Project basis:** Part I — official Topic 7 (resource-management simulation); Part II — AI Agents & Automation

## Abstract

PawPal investigates a finite Markov Decision Process (MDP) for selecting actions in a fictional dog-care scheduling environment. Owner-entered observations are mapped to one of 24 simulated states. A fixed-rule baseline is compared with policy iteration and value iteration, and an interactive Streamlit dashboard makes the learned policy accessible. In 100 evaluation runs of 60 simulated steps each, the optimized policies improved mean reward per step from −3.933 to −3.359. These are results from a designed simulation and do not measure animal health.

Part II adds an optional language explanation and automated reporting. The final tested configuration uses Groq's `openai/gpt-oss-20b` model to explain the action already selected by the policy. An n8n Cloud workflow receives the recommendation and summary through an HTTP webhook and returns a JSON response. The end-to-end demonstration was successful on 12 December 2026 (HTTP 200, `"accepted": true`).

## 1. Introduction

Feeding, walking, resting, and restocking are sequential actions: each decision changes the simulated situation in which the next decision is made. A fixed routine can be simple but may not react to changes in the assumed schedule or food availability. PawPal studies whether planning over a small stochastic transition model improves the total reward defined for that environment.

The project is deliberately bounded. Inputs represent owner observations and invented scheduling indicators, not clinical measurements. The central question is how different decision procedures behave in a controlled model, followed by how their outputs can be explained and reported without allowing a generative model to override the decision policy.

## 2. Part I — Problem formulation and reinforcement learning

### 2.1. Finite MDP

A state is represented as `(meal_clock, walk_due, tired_reported, food_available)`. The meal clock takes three values and the other components are binary, producing **24 states**. The available actions are **Feed, Walk, Rest, Restock**.

The MDP defines a transition tensor `P(s' | s, a)` and a reward tensor `R(s, a, s')`. Transitions include probabilistic advancement of the meal clock and recurrence of the walk-due flag. The reward penalizes action costs, invalid actions, and unfavorable simulated indicators. These probabilities and penalties are intentionally specified for the project; they are not estimated from real dog-care data. The discount factor is **γ = 0.92**.

### 2.2. Dynamic programming methods

**Policy evaluation** estimates the value of a fixed policy with the Bellman expectation update:

\[
V_\pi(s) \leftarrow \sum_{s'} P(s'\mid s,\pi(s))\left[R(s,\pi(s),s')+\gamma V_\pi(s')\right].
\]

**Policy iteration** alternates policy evaluation and policy improvement until its policy stabilizes.

**Value iteration** repeatedly applies the Bellman optimality update:

\[
V_{k+1}(s)=\max_a \sum_{s'}P(s'\mid s,a)\left[R(s,a,s')+\gamma V_k(s')\right].
\]

These are model-based dynamic-programming algorithms acting on the known MDP, not model-free Q-learning algorithms. Policy iteration uses iterative policy evaluation in this implementation.

### 2.3. Evaluation protocol and results

A fixed-rule routine, the policy-iteration policy, and the value-iteration policy were each evaluated on **100 stochastic trajectories** (seeds 0–99), with **60 simulated steps per trajectory** and the same initial state. The metrics include reward per step, meal-overdue frequency, walk-due frequency, reported tiredness, and action frequencies.

| Method | Mean reward / step | SD across seeds | Meal-overdue frequency |
|---|---:|---:|---:|
| Fixed routine | −3.933 | 0.631 | 11.2% |
| Policy iteration | −3.359 | 0.458 | 7.3% |
| Value iteration | −3.359 | 0.458 | 7.3% |

The optimized policies achieved a higher (less negative) average reward than the manually defined routine. Policy iteration and value iteration selected the same action in all 24 states; their state-value estimates differed by less than approximately `2 × 10⁻¹²`. Since both algorithms optimize the same finite discounted MDP, their agreement is consistent with the model's mathematical formulation.

The optimized policy reduced simulated meal-overdue frequency, but it did not improve every individual metric. In particular, the walk-due frequency was higher than under the fixed routine. This is a consequence of the chosen reward weights: optimization favors the aggregate objective rather than every component separately.

Actual project figures and data are saved in:

- `results/comparison_and_convergence.png`
- `results/policy_visualization.png`
- `results/experiment_summary.csv`
- `results/per_seed_results.csv`
- `results/policy_table.csv`
- `results/trained_policies.npz`

## 3. Part II — AI explanation and reporting

### 3.1. User interface and assistant

The Streamlit application provides four views: owner check-in, interactive simulation, RL experiments, and AI assistant with n8n reporting. In the check-in view, the owner enters hours since the last logged meal, whether a walk was logged, whether the dog appears tired, and whether food is available. Those observations are converted into the MDP state, and the policy selects one of the four supported actions.

Part II does not replace that policy with a language model. The model is only asked to **explain an action already selected by the algorithm**. The final working application supports a deterministic explanation and, when enabled, an online Groq explanation using `openai/gpt-oss-20b`. Groq requires a private API key and available service quota. It is not responsible for changing policy actions or inferring a real dog's health.

### 3.2. n8n workflow

The application sends an HTTP POST request containing a simulated state, selected action, explanation, and educational disclaimer. The imported n8n workflow has three nodes:

1. **Receive care summary:** accepts the webhook request.
2. **Validate and format:** checks the project, supported action, and state representation, then builds a structured report.
3. **Return care report:** responds to the calling application with JSON.

A standalone local HTTP smoke test also exists, but it is distinct from the n8n Cloud demonstration. The workflow was imported and exercised successfully in n8n Cloud on **12 December 2026**. The final PawPal screenshot showed the policy action **Feed**, `Explanation source: groq`, and **HTTP 200** with an n8n response containing `"accepted": true`. This confirms a successful end-to-end request for the tested scenario, not continuous availability of a temporary webhook URL.

### 3.3. Integrated pipeline

`Owner observations → MDP state → optimized policy action → Groq explanation → HTTP webhook → n8n validation and formatting → JSON response`

The division of responsibilities is deliberate: the policy chooses an action, the LLM explains it, and n8n handles reporting. A successful webhook response demonstrates that the data traveled through the reporting workflow, but it does not establish that the recommendation would be suitable for a real animal.

## 4. Discussion and limitations

PawPal is an intentionally small educational model. It has 24 states, assumes a known transition model, and uses designer-defined rewards. It does not observe a dog's physiological condition, identify individual dietary or exercise needs, or account for breed, age, and medical history. Owner-entered data and simulated rewards cannot support veterinary decisions.

Within that limited scope, the project implements a complete model-based decision pipeline: construct an MDP, compute and compare optimized policies, evaluate them through repeated stochastic simulations, and inspect the consequences of the reward definition. The separate assistant and reporting workflow make those policy decisions easier to communicate without transferring decision authority to a generative model.

## Project resources

The source code, RL notebook, actual experiment outputs, trained policy, and n8n workflow are available at:

https://github.com/SofiaTadevosyan/PawPal-Virtual-Dog-Care-AI2/tree/main/PawPal_GitHub
