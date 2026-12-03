"""실제 상태 진단과 최적해의 horizon을 별도 그림으로 저장합니다."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_run(path,output):
    """저장된 NPZ 로그에서 안전성, 추종성, 예측 및 계산시간 그래프를 만든다."""
    # Windows에서는 열린 NpzFile 핸들이 남아 있으면 임시 결과 폴더를 지우지 못한다.
    # 필요한 배열을 메모리에 복사한 뒤 즉시 파일을 닫는다.
    with np.load(path,allow_pickle=False) as loaded:
        z={name:loaded[name] for name in loaded.files}
    out=Path(output)
    geometry=str(z['geometry']) if 'geometry' in z else 'center'
    distance_name='surface clearance' if geometry=='surface' else 'center distance'
    scenario=str(z['scenario']) if 'scenario' in z else 'unknown'
    method=str(z['method']) if 'method' in z else 'unknown'
    preference_mode=str(z['preference_mode']) if 'preference_mode' in z else 'held_current'
    t=z['time'];d=z['diagnostics'];colors=['tab:blue','tab:green'];labels=['Left','Right']
    fig,axs=plt.subplots(7,1,figsize=(13,18),sharex=True,layout='constrained')
    for j in range(3):axs[0].plot(t,z['p_obs'][:,j],label=['x','y','z'][j])
    axs[0].set_ylabel('Obstacle [m]')
    for a in range(2):
        c=colors[a];label=labels[a]
        axs[1].plot(t,d[:,a,0],color=c,label=f'{label} min {distance_name}')
        axs[1].plot(t,d[:,a,6],color=c,ls=':',label=f'{label} current-state Dpref candidate')
        if 'd_pref_control' in z:
            axs[1].step(t,z['d_pref_control'][:,a],where='post',color=c,ls='--',
                        label=f'{label} applied Dpref ({preference_mode})')
        axs[2].plot(t,d[:,a,1],color=c,label=label)
        axs[3].plot(t,np.minimum(d[:,a,2],4.),color=c,label=label)
        for j,ls,name in [(3,'-','Rd'),(4,'--','Rv'),(5,':','RTTC')]:
            axs[4].plot(t,d[:,a,j],color=c,ls=ls,label=f'{label} {name}')
        axs[5].plot(t,z['target_error'][:,a],color=c,label=label)
    axs[1].axhline(float(z['d_safe']),color='red',label='Dsafe (soft penalty by default)')
    axs[1].axhline(float(z['d_pref_max']),color='orange',ls=':',label='Dpref max')
    axs[1].set_ylabel(f'{distance_name.title()} [m]');axs[2].set_ylabel('Closing speed [m/s]')
    axs[3].set_ylabel('TTC [s], clipped at 4');axs[4].set_ylabel('Risk [0,1]')
    axs[5].set_ylabel('Target error [m]')
    axs[6].plot(z['solve_time'],z['solve_solve_time']*1000.,'.')
    axs[6].set_ylabel('Solve call [ms]');axs[6].set_xlabel('Simulation time [s]')
    for ax in axs:
        ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:ax.legend(ncol=2,fontsize=8)
    fig.suptitle(f'{scenario} / {method} / {geometry}; fixed preference weight={float(z["w_pref"]):g}')
    fig.savefig(out/'01_measured_state_diagnostics.png',dpi=160);plt.close(fig)
    valid=np.flatnonzero(z['solve_success'])
    if not len(valid):return
    selected=np.unique(valid[[0,len(valid)//2,-1]])
    fig,axs=plt.subplots(len(selected),2,figsize=(12,3.5*len(selected)),squeeze=False,layout='constrained')
    for row,index in enumerate(selected):
        h=z['solve_horizon'][index]
        for a in range(2):
            offset=8*a;ax=axs[row,a];k=np.arange(h.shape[1])
            ax.plot(k,h[offset,:],label=f'Predicted min {distance_name}')
            ax.plot(k,h[offset+6,:],label=f'Dpref ({preference_mode})')
            ax.axhline(float(z['d_safe']),c='red',label='Dsafe')
            ax.set(title=f'{labels[a]}: solve t={z["solve_time"][index]:.3f}s',xlabel='Prediction stage k',ylabel='Distance [m]')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(out/'02_prediction_horizons.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for j,name in enumerate(z['cost_names']):ax.plot(z['solve_time'][valid],z['solve_costs'][valid,j],label=str(name))
    ax.set_yscale('symlog',linthresh=1e-5)
    ax.set(xlabel='Solve time [s]',ylabel='Optimal objective contribution',title='Costs of full optimized horizon (not measured stage cost)')
    ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.25)
    fig.savefig(out/'03_objective_contributions.png',dpi=160);plt.close(fig)
