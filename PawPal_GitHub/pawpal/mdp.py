"""Small stochastic Markov model for a fictional dog's *care schedule*.

Variables are scheduling indicators, NOT measured health, hunger or happiness.
There are 24 states = 3 meal-clock bins x 2 walk-due flags x 2 tired flags x 2 food flags.
The simulated dynamics are assumptions for a teaching example, not veterinary guidance.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np

ACTIONS = ("Feed", "Walk", "Rest", "Restock")
STATES = tuple(product(range(3), range(2), range(2), range(2)))
INDEX = {s: i for i, s in enumerate(STATES)}

@dataclass(frozen=True)
class Settings:
    gamma: float = 0.92
    meal_clock_advance: float = 0.40
    walk_due_return: float = 0.22


def state_from_observations(hours_since_meal: float, walked_today: bool,
                            appears_tired: bool, food_available: bool):
    """Map reported observations to an illustrative schedule state.

    Meal bins represent *time since last logged meal*, not a nutrition assessment.
    """
    if hours_since_meal < 0:
        raise ValueError("Hours since meal cannot be negative")
    meal_bin = 0 if hours_since_meal < 4 else 1 if hours_since_meal < 8 else 2
    return (meal_bin, int(not walked_today), int(appears_tired), int(food_available))


def transition_candidates(state, action, settings=Settings()):
    """Return (probability, next_state, reward) tuples.

    For each step: apply an action, then independently allow simulated time to
    increase the meal-clock bin and make a walk due again. All probabilities sum to 1.
    """
    if action not in ACTIONS:
        raise ValueError(f"Unknown action: {action}")
    meal, walk_due, tired, food = state
    illegal = False
    if action == "Feed":
        if food:
            meal, food = 0, 0
        else:
            illegal = True
    elif action == "Walk":
        if not tired:
            walk_due, tired = 0, 1
        else:
            illegal = True  # do not force an activity when the owner reports fatigue
    elif action == "Rest":
        tired = 0
    elif action == "Restock":
        food = 1

    action_cost = {"Feed": 0.6, "Walk": 0.8, "Rest": 0.25, "Restock": 1.25}[action]
    if illegal:
        action_cost += 5.0
    candidates = {}
    for adv, walk_return in product((0, 1), repeat=2):
        p = ((settings.meal_clock_advance if adv else 1-settings.meal_clock_advance) *
             (settings.walk_due_return if walk_return else 1-settings.walk_due_return))
        m2 = min(2, meal + adv)
        w2 = 1 if walk_return else walk_due
        next_state = (m2, w2, tired, food)
        penalty = (0, 1.5, 5.0)[m2] + 2.1*w2 + 2.5*tired
        reward = -(action_cost + penalty)
        prev_p, prev_pr = candidates.get(next_state, (0., 0.))
        candidates[next_state] = (prev_p+p, prev_pr+p*reward)
    return [(p, ns, pr/p) for ns, (p, pr) in candidates.items()]


def build_mdp(settings=Settings()):
    """P[s,a,s'], R[s,a,s']: transition and conditional expected reward."""
    n, m = len(STATES), len(ACTIONS)
    P = np.zeros((n, m, n), dtype=float)
    reward_mass = np.zeros_like(P)
    for si, s in enumerate(STATES):
        for ai, a in enumerate(ACTIONS):
            for p, ns, r in transition_candidates(s, a, settings):
                j = INDEX[ns]
                P[si,ai,j] += p
                reward_mass[si,ai,j] += p*r
    R = np.divide(reward_mass, P, out=np.zeros_like(P), where=P>0)
    assert np.allclose(P.sum(axis=2), 1.0)
    return P, R


def q_values(P, R, V, gamma):
    return np.sum(P * (R + gamma * V[None,None,:]), axis=2)


def policy_evaluation(P, R, policy, gamma=.92, tol=1e-11, max_iter=10000):
    """Iterative Bellman expectation updates for a deterministic fixed policy."""
    V = np.zeros(P.shape[0])
    history=[]
    rows = np.arange(P.shape[0])
    for _ in range(max_iter):
        next_v = np.sum(P[rows,policy,:]*(R[rows,policy,:]+gamma*V),axis=1)
        error = float(np.max(np.abs(next_v-V)))
        history.append(error)
        V = next_v
        if error < tol:
            return V, history
    raise RuntimeError('Policy evaluation did not converge')


def policy_iteration(P, R, gamma=.92, tol=1e-11):
    policy = np.full(P.shape[0], ACTIONS.index('Rest'), dtype=int)
    changes=[]
    for i in range(100):
        V, _ = policy_evaluation(P,R,policy,gamma=gamma,tol=tol)
        new_policy = np.argmax(q_values(P,R,V,gamma),axis=1)
        count = int(np.count_nonzero(new_policy != policy))
        changes.append(count)
        if count == 0:
            return policy,V,changes
        policy=new_policy
    raise RuntimeError('Policy iteration did not converge')


def value_iteration(P, R, gamma=.92, tol=1e-11):
    V = np.zeros(P.shape[0]); history=[]
    for _ in range(10000):
        next_v=np.max(q_values(P,R,V,gamma),axis=1)
        error=float(np.max(np.abs(next_v-V)))
        history.append(error)
        V=next_v
        if error<tol:
            policy=np.argmax(q_values(P,R,V,gamma),axis=1)
            return policy,V,history
    raise RuntimeError('Value iteration did not converge')


def fixed_policy():
    """Easy-to-explain baseline: a simple human-written schedule rule."""
    result=[]
    for meal,walk_due,tired,food in STATES:
        if meal >= 1 and food: action='Feed'
        elif meal >= 1 and not food: action='Restock'
        elif walk_due and not tired: action='Walk'
        else: action='Rest'
        result.append(ACTIONS.index(action))
    return np.asarray(result,dtype=int)


def simulate(policy, P, R, seed=0, steps=50, start=None):
    rng=np.random.default_rng(seed)
    si=INDEX[start if start is not None else (1,1,0,1)]
    records=[]
    for t in range(steps):
        a=int(policy[si]); j=int(rng.choice(len(STATES),p=P[si,a]))
        r=float(R[si,a,j]); s=STATES[j]
        records.append({'step':t+1,'action':ACTIONS[a],'reward':r,
                        'meal_clock':s[0],'walk_due':s[1],'tired':s[2],
                        'food_available':s[3]})
        si=j
    return records
