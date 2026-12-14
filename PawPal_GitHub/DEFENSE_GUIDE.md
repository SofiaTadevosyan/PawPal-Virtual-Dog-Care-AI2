# PawPal — Defense preparation (5–10 minutes per part)

## A 60-second opening

"PawPal is an educational virtual dog-care scheduler. I chose it because ordinary routines do not adapt to changing circumstances. I modelled four simple decisions—feed, walk, rest and restock—as a Markov Decision Process. The state has 24 possible combinations of scheduling indicators. I evaluated a fixed baseline, then optimized the policy with policy iteration and value iteration. I also built an interactive application where a user enters observations and receives the policy's recommendation. A separate AI assistant explains the recommendation and can forward a summary to n8n. None of the indicators is a medical measurement."

## Part I: what to show (about five minutes)

1. Describe the 24-state MDP and four actions.
2. Explain one transition: after a Walk, walk-due becomes false and tired becomes true; simulated time can make the walk due again.
3. Explain penalties: simulated overdue meal, due walk, tiredness, wasted actions.
4. Define policy evaluation: expected long-term score of an existing rule.
5. Contrast policy iteration (evaluation then improvement) with value iteration (max backup at each step).
6. Show `results/comparison_and_convergence.png` and highlight both optimizers agree.
7. Open the simulator, click `Walk`, show the changed state and reward.

## Part II: what to show (about five minutes)

1. Enter owner observations in the app.
2. Show the policy action, then generate a plain-language explanation.
3. If Ollama is available, activate local LLM mode and repeat. Explain that the LLM communicates, not optimizes.
4. If n8n is set up, activate test listener, send report, and show three successful nodes.
5. Distinguish what was verified locally from what was verified with n8n.

## Questions you should be able to answer

**What is the state?** Three meal-clock bins times two walk-due, two tired-report, and two food-availability states: 24.

**What is an action?** Feed, Walk, Rest, Restock.

**Why is it Markov?** The *simulator* assumes the next-state distribution depends only on the current modeled state and action, not the entire history. That is a modeling assumption, not a claim about actual dogs.

**How are transition probabilities known?** They are specified by the designer; the project does not estimate them from veterinary data.

**What is the reward?** A negative weighted cost for unfavorable simulated states and action expenses. The optimizer aims to make it as high (less negative) as possible.

**Why is the mean reward negative?** Because every step has costs, so avoiding large penalties gives a better, less negative score.

**Why do both algorithms agree?** They optimize the same small discounted MDP and converge to the same optimal policy under the given rules.

**Why does the optimized policy still leave walks due?** The reward combines competing penalties. It prioritizes some improvements over others; optimization does not guarantee all individual metrics improve.

**Is it real reinforcement learning?** Policy iteration and value iteration are model-based dynamic-programming reinforcement learning techniques taught in Topic 7. There is no neural-network training or model-free experience learning here.

**How does the app know the real dog’s condition?** It does not. A person enters observational logs. The program maps them to simplified states, and the recommendation applies only to the simulation assumptions.

**What does the LLM do?** It turns an already-computed simulated action into plain language; it cannot overwrite the optimizer's decision.

**What does n8n do?** Receives a structured recommendation and returns a formatted report. This is separate from the dynamic programming policy.

**What is not complete until I test it?** The n8n Cloud deployment and optional local Ollama integration require running them in your environment. The included local HTTP smoke test alone does not prove either service works.
