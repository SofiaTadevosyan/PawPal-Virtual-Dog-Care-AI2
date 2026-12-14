# PawPal AI: Adaptive Virtual Dog-Care Scheduling and an AI Assistant

**Student:** Sofya Tadevosyan  
**Course:** Artificial Intelligence 2, UFAR  
**Project basis:** Part I, official Topic 7 (resource-management simulation); Part II, AI Agents & Automation

## Abstract

PawPal explores the use of a finite Markov Decision Process (MDP) to plan simple actions in a fictional dog-care schedule. The system accepts simplified owner-entered observations, maps them into one of 24 simulated states, and compares a fixed scheduling rule with two dynamic-programming algorithms: policy iteration and value iteration. A Streamlit interface supports manual interaction, and an optional local language model can explain an already-computed action. An importable n8n workflow processes structured care summaries. Across 100 seeds of 60 simulated steps, the optimized policy improved the mean reward per step from -3.933 to -3.359. These values measure only the designed simulator, not animal health.

## 1. Introduction

Scheduling decisions are sequential. Feeding, walking, resting, and preparing supplies can change the conditions that matter to the next decision. A simple fixed routine does not react to every circumstance. PawPal tests whether a policy optimized over a small assumed state-transition model performs better than a human-written scheduling rule. The project is intentionally not presented as veterinary advice: variables are fictional scheduling indicators rather than clinical measurements.

## 2. Part I — Formal problem

The simulated state is `(meal_clock, walk_due, tired_reported, food_available)`. The meal clock has three categories, and the other dimensions have two, producing 24 states. Four actions are available: Feed, Walk, Rest, Restock. Action transitions are followed by two independent probabilistic events that advance the meal clock or reintroduce an outstanding walk. A stochastic transition tensor `P(s' | s,a)` and a reward tensor `R(s,a,s')` are explicitly constructed. The reward gives penalties for action costs, invalid actions, and unfavorable simulated indicators. The discount factor is 0.92.

The model does not infer physical health. Owner reports are mapped to predefined categories, and all transition probabilities and penalties are assumptions made for a teaching example.

### 2.1. Dynamic programming

**Policy evaluation** computes the value of a fixed policy by iterating the Bellman expectation equation:

`V_pi(s) = sum_s' P(s'|s,pi(s)) [R(s,pi(s),s') + gamma V_pi(s')]`.

**Policy iteration** repeatedly evaluates a candidate policy and makes it greedy with respect to the resulting values until no actions change.

**Value iteration** repeatedly applies the Bellman optimality update:

`V_new(s) = max_a sum_s' P(s'|s,a) [R(s,a,s') + gamma V(s')]`.

Both methods optimize the *same known transition model*. In this particular project, policy iteration is implemented with iterative policy evaluation, and value iteration uses full Bellman backups. These are dynamic-programming planners, not model-free Q-learning methods.

### 2.2. Evaluation protocol and outcomes

For each of the three policies, 100 simulated trajectories were generated with seeds 0–99. Every trajectory lasted 60 steps and began from the same initial state. Measured metrics include reward per time step, simulated meal-overdue frequency, walk-due frequency, tiredness frequency, and action counts.

| Method | Average reward / step | SD across seeds | Meal-overdue frequency |
|---|---:|---:|---:|
| Fixed routine | -3.933 | 0.631 | 11.2% |
| Policy iteration | -3.359 | 0.458 | 7.3% |
| Value iteration | -3.359 | 0.458 | 7.3% |

The optimized policy improved the mean reward relative to the manually defined fixed strategy. Policy iteration and value iteration agreed on the chosen action for every one of the 24 states, with maximum numerical value discrepancy below 2e-12. This agreement is expected because both solve the same finite discounted MDP.

An important observation is that the optimized policy reduces simulated meal overdue frequency but allows a somewhat higher walk-due frequency than the baseline. This illustrates the consequence of choosing relative weights for competing objectives in the reward definition. It is not valid to say that the optimized policy is better on all individual criteria.

Figures: `results/comparison_and_convergence.png`, `results/policy_visualization.png`.

## 3. Part II — Human interface and report automation

The app has four views: owner check-in, manual simulator, experimental results, and AI assistant. In check-in mode, a user enters the elapsed time since the last logged meal, whether a walk was logged today, whether the dog appears tired, and whether food is currently available. These inputs map to one of the modeled MDP states. The optimized policy provides a simulated action.

The assistant is restricted to *explaining* that action. In basic mode it uses a deterministic description. In optional local-LLM mode it sends a fixed context to Qwen3 through Ollama and requests a concise explanation without changing the policy. No external paid API is required. The system also includes an HTTP publisher and an n8n JSON workflow that receives the result, validates it, formats the response, and returns JSON.

The Python-to-local-HTTP request is tested in `pawpal.webhook_smoketest`. The n8n JSON workflow has been prepared for import; successful deployment on an actual n8n instance must be verified separately, and an LLM-backed demo requires Ollama to be installed and running.

## 4. Limitations and conclusions

PawPal is a finite educational MDP with designer-chosen transitions and reward penalties. Observed values are owner inputs, not physiological measurements. The finite state abstraction omits breed, age, individual medical needs, and many real-world factors. It is therefore inappropriate to interpret care actions as real veterinary recommendations.

Within this limited setting, the project reproduces a correct dynamic-programming workflow: construct a transition model, evaluate a baseline, optimize with policy iteration and value iteration, compare behavior over repeated stochastic trials, and inspect the sensitivity of outcomes to the reward definition. A separate user-facing assistant communicates policy choices without giving a generative model authority over the decision rule.
