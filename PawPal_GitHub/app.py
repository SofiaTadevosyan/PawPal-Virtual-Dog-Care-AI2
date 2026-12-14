"""Streamlit UI: run `streamlit run app.py` from the project root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from pawpal.mdp import (ACTIONS,STATES,INDEX,build_mdp,fixed_policy,
                        policy_iteration,value_iteration,simulate)
from pawpal.assistant import structured_recommendation,explanation,send_webhook,groq_explanation

ROOT=Path(__file__).parent
st.set_page_config(page_title='PawPal | Sofya AI2',page_icon='🐕',layout='wide')
st.title('🐕 PawPal — Virtual Dog Care AI')
st.caption('An educational care-scheduling simulation, not a real health assessment or veterinary tool.')

@st.cache_resource
def get_models():
    P,R=build_mdp()
    pi,values,changes=policy_iteration(P,R)
    vi,_,errors=value_iteration(P,R)
    return P,R,pi,vi,values,changes,errors
P,R,pi,vi,values,changes,errors=get_models()

mode=st.sidebar.radio('Explore', ['1 · Care check-in','2 · Interactive simulation','3 · RL experiments','4 · AI assistant & n8n'])

if mode == '1 · Care check-in':
    st.subheader('Owner-reported information')
    st.write('These fields are **observations entered by a person**. The application does not measure the dog.')
    hours=st.slider('Hours since last logged meal',0,16,6)
    walked=st.checkbox('A walk was logged today',value=False)
    tired=st.checkbox('Owner reports the dog appears tired',value=False)
    food=st.checkbox('Food available at home',value=True)
    c=structured_recommendation(hours,walked,tired,food,pi)
    st.info(f"Optimized **simulated** action: **{c['policy_action']}**")
    st.code(f"State (meal-clock, walk-due, tired, food-available) = {c['simulated_state']}")
    st.write('The learned policy is a 24-state lookup table computed by policy iteration; it is not a prediction of medical need.')

elif mode == '2 · Interactive simulation':
    st.subheader('Try the actions yourself')
    st.write('The next state is sampled from the simulation model. The same action can lead to slightly different outcomes.')
    if 'state' not in st.session_state:st.session_state.state=(1,1,0,1)
    if 'log' not in st.session_state:st.session_state.log=[]
    if 'rng' not in st.session_state:st.session_state.rng=np.random.default_rng(42)
    state=st.session_state.state
    cols=st.columns(4)
    for col,lab,val in zip(cols,['Meal clock','Walk due','Owner-reported tired','Food available'],
                            [str(state[0])+' / 2', 'Yes' if state[1] else 'No',
                             'Yes' if state[2] else 'No','Yes' if state[3] else 'No']):col.metric(lab,val)
    st.success(f"Optimal simulated action: {ACTIONS[pi[INDEX[state]]]}")
    buttons=st.columns(4)
    for j,name in enumerate(ACTIONS):
        if buttons[j].button(name,use_container_width=True):
            i=INDEX[state]; ni=int(st.session_state.rng.choice(len(STATES),p=P[i,j])); r=R[i,j,ni]
            st.session_state.state=STATES[ni]
            st.session_state.log.append({'Action':name,'Reward':round(float(r),2),'New state':str(STATES[ni])})
            st.rerun()
    if st.button('Reset simulation'):
        st.session_state.state=(1,1,0,1);st.session_state.log=[];st.rerun()
    if st.session_state.log:st.dataframe(pd.DataFrame(st.session_state.log),hide_index=True,use_container_width=True)

elif mode == '3 · RL experiments':
    st.subheader('Part I — policy comparison')
    st.write('All results come from a synthetic 24-state MDP. Optimized policies solve the *assumed model*, not real-world dog care.')
    results_path=ROOT/'results'/'experiment_summary.csv'
    if results_path.exists():
        st.dataframe(pd.read_csv(results_path),hide_index=True,use_container_width=True)
    else:st.warning('Run: python -m pawpal.experiments')
    images=['comparison_and_convergence.png','policy_visualization.png']
    for fname in images:
        path=ROOT/'results'/fname
        if path.exists():st.image(str(path),caption=fname,use_container_width=True)
    st.metric('Policy iteration / value iteration agreement',f'{100*np.mean(pi==vi):.0f}%')
    st.write('### Example learned policy lookup')
    st.dataframe(pd.read_csv(ROOT/'results'/'policy_table.csv').head(12) if (ROOT/'results'/'policy_table.csv').exists() else pd.DataFrame(),hide_index=True)

else:
    st.subheader('Part II — explain a policy decision')
    hours=st.slider('Hours since last logged meal',0,16,6,key='hours_llm')
    walked=st.checkbox('Walk logged today',value=False,key='walk_llm')
    tired=st.checkbox('Owner reports tired',value=False,key='tired_llm')
    food=st.checkbox('Food available',value=True,key='food_llm')
    use_groq=st.checkbox('Ask Groq AI online (optional)',value=False)
    webhook=st.text_input('n8n test/production webhook URL (optional)',value='',type='password')
    st.caption('When using a test webhook, enable n8n’s listener immediately before sending. No webhook URL is saved in source code.')
    if st.button('Generate care summary',type='primary'):
        ctx=structured_recommendation(hours,walked,tired,food,pi)
        msg,source=groq_explanation(ctx) if use_groq else explanation(ctx)
        st.session_state.recommendation=(ctx,msg,source)
    if 'recommendation' in st.session_state:
        ctx,msg,source=st.session_state.recommendation
        st.write('**Policy action:**',ctx['policy_action'])
        st.write('**Assistant response:**',msg)
        st.caption(f'Explanation source: {source}')
        if webhook and st.button('Send summary to n8n'):
            try:
                response=send_webhook(ctx,msg,webhook)
                st.success(f"HTTP {response['http_status']} — workflow returned a response")
                st.code(response['body'])
            except Exception as exc:st.error(f'Webhook request failed: {exc}')
