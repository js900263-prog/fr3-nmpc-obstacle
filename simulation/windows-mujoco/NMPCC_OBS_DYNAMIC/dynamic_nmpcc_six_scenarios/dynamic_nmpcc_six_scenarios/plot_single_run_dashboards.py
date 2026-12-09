"""Create six headless multi-panel dashboards from one run_logs.npz file."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LEFT, RIGHT, SAFE, PREF, INFL = "#2678B2", "#2CA25F", "#D62728", "#6A3D9A", "#FF8C00"


def _get(data, name, default=()):
    return np.asarray(data[name]) if name in data.files else np.asarray(default)


def _save(fig, output: Path, stem: str):
    fig.tight_layout()
    fig.savefig(output / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _closest_band(axes, t, distance):
    if len(t) and distance.size:
        index = int(np.nanargmin(np.min(distance, axis=(1,2))))
        center = t[index]
        for ax in np.ravel(axes):
            ax.axvspan(max(t[0], center-.15), min(t[-1], center+.15), color="0.8", alpha=.25)


def plot_all(npz_path: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(npz_path, allow_pickle=True)
    t, distance, diag = _get(data,"time"), _get(data,"distance"), _get(data,"diagnostics")
    d_safe=float(_get(data,"d_safe",[.08])); d_inf=float(_get(data,"d_inf",[.25]))
    dpc=_get(data,"d_pref_control"); pobs=_get(data,"p_obs"); vobs=_get(data,"v_obs")

    fig, ax = plt.subplots(3,2,figsize=(13,10),sharex=True)
    if distance.size:
        ax[0,0].plot(t,np.min(distance[:,0],axis=1),color=LEFT,label="left min clearance")
        ax[0,0].plot(t,np.min(distance[:,1],axis=1),color=RIGHT,label="right min clearance")
    ax[0,0].axhline(d_safe,color=SAFE,label="D_safe"); ax[0,0].axhline(d_inf,color=INFL,label="D_influence")
    if dpc.size: ax[0,0].plot(t,dpc[:,0],color=PREF,ls="--",label="D_pref L")
    if diag.size:
        for k,label in enumerate(("R_d","R_v","R_TTC")): ax[0,1].plot(t,diag[:,0,3+k],label=label)
        ax[1,0].plot(t,diag[:,0,2],color=LEFT,label="TTC L"); ax[1,0].plot(t,diag[:,1,2],color=RIGHT,label="TTC R")
        ax[2,0].plot(t,diag[:,0,7],label="D_static"); ax[2,0].plot(t,diag[:,0,6],color=PREF,label="clipped D_pref")
    if vobs.size: ax[1,1].plot(t,np.linalg.norm(vobs,axis=1),color="k",label="obstacle speed")
    acc=_get(data,"estimated_obstacle_acceleration")
    if acc.size: ax[1,1].plot(t,np.linalg.norm(acc,axis=1),ls="--",label="estimated |a|")
    raw=_get(data,"d_pref_raw"); contrib=_get(data,"risk_contributions")
    if raw.size: ax[2,0].plot(t,raw[:,0],ls=":",label="raw D_pref")
    costs=_get(data,"solve_costs"); st=_get(data,"solve_time")
    names=[str(x) for x in _get(data,"cost_names")]
    if costs.size:
        for name in ("obstacle","direction_bias","task"):
            if name in names: ax[2,1].plot(st,costs[:,names.index(name)],label=name)
    for a in ax.ravel(): a.grid(alpha=.25); a.legend(fontsize=7); a.set_xlabel("time [s]")
    ax[0,0].set_ylabel("distance [m]"); ax[1,0].set_ylabel("TTC [s]")
    fig.suptitle("Dashboard 1 — Safety, risk, and preferred clearance")
    _save(fig,output,"dashboard_1_safety_risk_dpref")

    fig, ax = plt.subplots(2,2,figsize=(12,9))
    rL,rR=_get(data,"rL"),_get(data,"rR"); target=_get(data,"target_error"); tau=_get(data,"tau")
    if rL.size: ax[0,0].plot(rL[:,0],rL[:,1],color=LEFT,label="left EE")
    if rR.size: ax[0,0].plot(rR[:,0],rR[:,1],color=RIGHT,label="right EE")
    if pobs.size: ax[0,0].plot(pobs[:,0],pobs[:,1],color="k",label="obstacle")
    if target.size: ax[0,1].plot(t,target[:,0],color=LEFT); ax[0,1].plot(t,target[:,1],color=RIGHT)
    if rL.size:
        cumL=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rL,axis=0),axis=1))]; cumR=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rR,axis=0),axis=1))]
        ax[1,0].plot(t,cumL,color=LEFT,label="left path"); ax[1,0].plot(t,cumR,color=RIGHT,label="right path")
    if tau.size:
        ax[1,1].plot(t,np.sqrt(np.mean(tau**2,axis=1)),label="torque RMS")
        ax[1,1].plot(t[1:],np.sqrt(np.mean(np.diff(tau,axis=0)**2,axis=1)),label="delta torque RMS")
    for a in ax.ravel(): a.grid(alpha=.25); a.legend(fontsize=8)
    fig.suptitle("Dashboard 2 — Paths and over-avoidance")
    _save(fig,output,"dashboard_2_path_detour")

    fig, ax = plt.subplots(2,2,figsize=(12,8),sharex=True)
    rel=_get(data,"relative_error"); relv=_get(data,"relative_velocity")
    if rel.size: ax[0,0].plot(t,np.linalg.norm(rel,axis=1),label="relative position error")
    if relv.size: ax[0,1].plot(t,np.linalg.norm(relv,axis=1),label="relative speed error")
    if target.size: ax[1,0].plot(t,target[:,0],color=LEFT); ax[1,0].plot(t,target[:,1],color=RIGHT)
    if costs.size and "relative_position" in names: ax[1,1].plot(st,costs[:,names.index("relative_position")],label="relative cost")
    _closest_band(ax,t,distance)
    for a in ax.ravel(): a.grid(alpha=.25); a.legend(fontsize=8)
    fig.suptitle("Dashboard 3 — Dual-arm cooperation")
    _save(fig,output,"dashboard_3_cooperation")

    fig, ax = plt.subplots(3,2,figsize=(13,10))
    pp=_get(data,"solve_predicted_positions"); tp=_get(data,"solve_true_positions"); pv=_get(data,"solve_predicted_velocities"); tv=_get(data,"solve_true_velocities")
    err=_get(data,"solve_position_error_by_stage"); sacc=_get(data,"solve_estimated_acceleration")
    if pp.size:
        ax[0,0].plot(st,tp[:, -1,0],color="k",label="true horizon-end x"); ax[0,0].plot(st,pp[:,-1,0],"--",label="pred horizon-end x")
        ax[0,1].plot(tp[:,:,0].ravel(),tp[:,:,1].ravel(),color="k",alpha=.4,label="true"); ax[0,1].plot(pp[:,:,0].ravel(),pp[:,:,1].ravel(),"--",alpha=.5,label="prediction")
    if err.size: ax[1,0].imshow(err.T,aspect="auto",origin="lower",extent=[st[0],st[-1],0,err.shape[1]-1]); ax[1,1].plot(st,np.sqrt(np.mean(err**2,axis=1)),label="position RMSE")
    if pv.size: ax[2,0].plot(st,np.linalg.norm(tv[:,-1],axis=1),color="k",label="true speed"); ax[2,0].plot(st,np.linalg.norm(pv[:,-1],axis=1),"--",label="pred speed")
    if sacc.size: ax[2,1].plot(st,np.linalg.norm(sacc,axis=1),label="estimated acceleration")
    for a in ax.ravel(): a.grid(alpha=.2); a.legend(fontsize=7)
    fig.suptitle("Dashboard 4 — Obstacle prediction")
    _save(fig,output,"dashboard_4_prediction")

    fig, ax = plt.subplots(2,2,figsize=(12,8))
    signed=_get(data,"pass_signed_coordinate")
    if rL.size: ax[0,0].plot(rL[:,0],rL[:,1],color=LEFT); ax[0,0].plot(rR[:,0],rR[:,1],color=RIGHT); ax[0,0].plot(pobs[:,0],pobs[:,1],color="k")
    if signed.size: ax[0,1].plot(t,signed[:,0],color=LEFT); ax[0,1].plot(t,signed[:,1],color=RIGHT); ax[0,1].axhline(0,color="k"); ax[1,0].fill_between(t,0,1,where=np.nanmean(signed,axis=1)<0,color=RIGHT,alpha=.4,label="behind")
    if costs.size and "direction_bias" in names: ax[1,1].plot(st,costs[:,names.index("direction_bias")],color=PREF,label="direction cost")
    if distance.size: ax[1,1].plot(t,np.min(distance,axis=(1,2)),color=SAFE,label="clearance")
    for a in ax.ravel(): a.grid(alpha=.25); a.legend(fontsize=8)
    fig.suptitle("Dashboard 5 — Pass-behind behavior")
    _save(fig,output,"dashboard_5_pass_behind")

    fig, ax = plt.subplots(2,2,figsize=(12,8))
    success=_get(data,"solve_success"); fallback=_get(data,"fallback"); iterations=_get(data,"solve_iterations"); objective=_get(data,"solve_objective")
    deadline=float(np.median(np.diff(st))) if len(st)>1 else np.nan
    if len(st): ax[0,0].plot(st,_get(data,"solve_solve_time"),label="solve time"); ax[0,0].axhline(deadline,color=SAFE,label="nominal deadline")
    if len(st): ax[0,1].hist(_get(data,"solve_solve_time"),bins=min(30,max(5,len(st)//2)))
    if success.size: ax[1,0].step(st,success.astype(int),where="post",label="solver success")
    if fallback.size: ax[1,0].step(t,fallback.astype(int),where="post",label="fallback",alpha=.6)
    if iterations.size: ax[1,1].plot(st,iterations,label="IPOPT iterations")
    if objective.size: ax[1,1].plot(st,objective,label="objective",alpha=.6)
    for a in ax.ravel(): a.grid(alpha=.25); a.legend(fontsize=8)
    fig.suptitle("Dashboard 6 — Solver and real-time behavior")
    _save(fig,output,"dashboard_6_solver_realtime")

    return sorted(str(path) for path in output.glob("dashboard_*"))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("npz"); parser.add_argument("--output",default=None)
    args=parser.parse_args(); path=Path(args.npz); output=Path(args.output) if args.output else path.parent/"dashboards"
    print(json.dumps(plot_all(path,output),indent=2,ensure_ascii=False))


if __name__ == "__main__": main()
