"""Run repeatable Part I experiments and save all result files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .mdp import (ACTIONS, STATES, INDEX, Settings, build_mdp, fixed_policy,
                  policy_evaluation, policy_iteration, value_iteration, simulate)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'

def main():
    OUT.mkdir(exist_ok=True)
    cfg=Settings(); P,R=build_mdp(cfg)
    baseline=fixed_policy()
    vb, hb=policy_evaluation(P,R,baseline,cfg.gamma)
    pi,vpi,changes=policy_iteration(P,R,cfg.gamma)
    vi,vvi,errors=value_iteration(P,R,cfg.gamma)
    agreement=float(np.mean(pi==vi))
    max_gap=float(np.max(np.abs(vpi-vvi)))
    np.savez_compressed(OUT/'trained_policies.npz',policy_iteration=pi,
                        value_iteration=vi,baseline=baseline,values=vvi)
    frame=pd.DataFrame([{'meal_clock':s[0],'walk_due':s[1], 'tired':s[2],
       'food_available':s[3], 'fixed':ACTIONS[baseline[i]],
       'policy_iteration':ACTIONS[pi[i]],'value_iteration':ACTIONS[vi[i]],
       'value':round(float(vvi[i]),3)} for i,s in enumerate(STATES)])
    frame.to_csv(OUT/'policy_table.csv',index=False)
    # Evaluate 100 seeds, same scenario and random seed for each policy.
    rows=[]
    for name,policy in [('Fixed rule',baseline),('Policy iteration',pi),('Value iteration',vi)]:
        for seed in range(100):
            rec=simulate(policy,P,R,seed=seed,steps=60)
            rows.append({'method':name,'seed':seed,
                'mean_reward':np.mean([x['reward'] for x in rec]),
                'meal_overdue_rate':np.mean([x['meal_clock']==2 for x in rec]),
                'walk_due_rate':np.mean([x['walk_due']==1 for x in rec]),
                'tired_rate':np.mean([x['tired']==1 for x in rec]),
                'feed_count':sum(x['action']=='Feed' for x in rec),
                'walk_count':sum(x['action']=='Walk' for x in rec)})
    pd.DataFrame(rows).to_csv(OUT/'per_seed_results.csv',index=False)
    results=pd.DataFrame(rows).groupby('method',sort=False).agg(
       mean_reward=('mean_reward','mean'),std_reward=('mean_reward','std'),
       meal_overdue_rate=('meal_overdue_rate','mean'),
       walk_due_rate=('walk_due_rate','mean'),tired_rate=('tired_rate','mean'),
       avg_feed_count=('feed_count','mean'),avg_walk_count=('walk_count','mean')).reset_index()
    results.round(4).to_csv(OUT/'experiment_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    axes[0].bar(results['method'],results['mean_reward'], yerr=results['std_reward'], capsize=4)
    axes[0].set_ylabel('Mean reward / time step (higher is better)')
    axes[0].set_title('100-seed policy comparison')
    axes[0].tick_params(axis='x',labelrotation=15)
    axes[1].plot(errors,label='Value iteration Bellman residual')
    axes[1].plot(np.arange(len(hb)),hb,label='Fixed policy evaluation residual',alpha=.7)
    axes[1].set_yscale('log');axes[1].set_xlabel('Update iteration')
    axes[1].set_ylabel('Maximum value change')
    axes[1].set_title('Convergence');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'comparison_and_convergence.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    # plot action by meal clock, walk due for the well-rested dog with food
    mat=np.array([[int(pi[INDEX[(m,w,0,1)]]) for w in range(2)] for m in range(3)])
    ax.imshow(mat,vmin=0,vmax=3,cmap='viridis')
    for m in range(3):
        for w in range(2):
            ax.text(w,m,ACTIONS[mat[m,w]],ha='center',va='center',color='white',weight='bold')
    ax.set_xticks([0,1],['Walk not due','Walk due'])
    ax.set_yticks([0,1,2],['Meal recent','Meal medium','Meal overdue'])
    ax.set_title('Optimized care policy: rested, food available')
    fig.tight_layout();fig.savefig(OUT/'policy_visualization.png',dpi=170);plt.close(fig)
    # Genuine state trajectory under trained policy
    trajectory=pd.DataFrame(simulate(pi,P,R,seed=7,steps=24))
    trajectory.to_csv(OUT/'example_trajectory.csv',index=False)
    report={'n_states':len(STATES),'n_actions':len(ACTIONS),
            'policy_agreement':agreement,'max_value_gap':max_gap,
            'policy_iteration_improvements':changes,
            'value_iteration_updates':len(errors),'evaluation_seeds':100,
            'steps_per_evaluation':60,
            'note':'Synthetic scenario and rewards: do not interpret as veterinary measurements.'}
    (OUT/'run_metadata.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('\nPawPal Part I: repeatable simulation results')
    print(results.round(3).to_string(index=False))
    print(f'Policy agreement: {agreement:.1%} | max value gap: {max_gap:.3g}')
    print(f'Saved outputs to: {OUT}')
    return results

if __name__=='__main__': main()
