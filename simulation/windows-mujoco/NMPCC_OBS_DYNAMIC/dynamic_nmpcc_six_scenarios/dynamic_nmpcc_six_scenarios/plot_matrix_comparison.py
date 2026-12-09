"""Create method/scenario heatmaps and trade-off plots from integrated_results.csv."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS=("min_distance_L_m","safe_violation_ratio","min_ttc_s","target_error_rms_m",
         "detour_ratio_L","relative_error_rms_m","torque_delta_rms_Nm","prediction_rmse_m",
         "solve_time_p95_s","deadline_miss_ratio")

def main():
    p=argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--output",default=None); a=p.parse_args()
    path=Path(a.csv); out=Path(a.output) if a.output else path.parent/"matrix_figures"; out.mkdir(parents=True,exist_ok=True)
    with path.open(encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    scenarios=sorted({r["scenario"] for r in rows if r.get("scenario")}); methods=sorted({r["method"] for r in rows if r.get("method")})
    fig,axes=plt.subplots(5,2,figsize=(15,22));
    for ax,metric in zip(axes.ravel(),METRICS):
        matrix=np.full((len(scenarios),len(methods)),np.nan)
        for i,s in enumerate(scenarios):
            for j,m in enumerate(methods):
                values=[float(r[metric]) for r in rows if r.get("scenario")==s and r.get("method")==m and r.get(metric) not in (None,"")]
                if values: matrix[i,j]=np.mean(values)
        image=ax.imshow(matrix,aspect="auto"); ax.set_title(metric); ax.set_xticks(range(len(methods)),methods,rotation=55,ha="right",fontsize=7); ax.set_yticks(range(len(scenarios)),scenarios,fontsize=7); fig.colorbar(image,ax=ax,shrink=.7)
    fig.tight_layout(); fig.savefig(out/"matrix_heatmaps.png",dpi=240); fig.savefig(out/"matrix_heatmaps.pdf"); plt.close(fig)
    pairs=(("min_distance_L_m","detour_ratio_L"),("safe_violation_ratio","target_error_rms_m"),("min_ttc_s","task_completion_time_s"),("relative_error_rms_m","min_distance_L_m"),("solve_time_p95_s","safe_violation_ratio"))
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    for ax,(x,y) in zip(axes.ravel(),pairs):
        for method in methods:
            points=[r for r in rows if r.get("method")==method and r.get(x) not in (None,"") and r.get(y) not in (None,"")]
            if points: ax.scatter([float(r[x]) for r in points],[float(r[y]) for r in points],label=method,s=20)
        ax.set_xlabel(x); ax.set_ylabel(y); ax.grid(alpha=.25)
    axes.ravel()[-1].axis("off"); axes.ravel()[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out/"tradeoff_scatter.png",dpi=240); fig.savefig(out/"tradeoff_scatter.pdf"); plt.close(fig)

if __name__=="__main__": main()
