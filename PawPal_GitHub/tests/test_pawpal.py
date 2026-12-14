import numpy as np
import pytest
from pawpal.mdp import (ACTIONS,STATES, INDEX, build_mdp, fixed_policy,
                        policy_evaluation,policy_iteration,value_iteration,state_from_observations,Settings)
from pawpal.assistant import structured_recommendation,explanation,send_webhook


def test_state_count_and_transition_probabilities():
    P,R=build_mdp()
    assert P.shape==(24,4,24)
    assert R.shape==P.shape
    assert np.allclose(P.sum(axis=2),1)
    assert np.all(np.isfinite(R))


def test_optimal_algorithms_agree():
    P,R=build_mdp()
    pi,vpi,_=policy_iteration(P,R)
    vi,vvi,_=value_iteration(P,R)
    assert np.array_equal(pi,vi)
    assert np.allclose(vpi,vvi,atol=1e-7)


def test_optimal_at_least_as_good_as_baseline_for_each_start_state():
    P,R=build_mdp()
    Vbaseline,_=policy_evaluation(P,R,fixed_policy())
    _,Vopt,_=value_iteration(P,R)
    assert np.all(Vopt>=Vbaseline-1e-7)


def test_observation_mapping_and_safeguards():
    assert state_from_observations(9,False,True,False)==(2,1,1,0)
    with pytest.raises(ValueError):state_from_observations(-1,True,False,True)
    P,R=build_mdp(); policy,_,_=value_iteration(P,R)
    ctx=structured_recommendation(9,False,True,False,policy)
    assert ctx['policy_action'] in ACTIONS
    output,source=explanation(ctx,use_ollama=False)
    assert source=='template' and ctx['policy_action'] in output
    with pytest.raises(ValueError):send_webhook(ctx,output,'ftp://example.com')
