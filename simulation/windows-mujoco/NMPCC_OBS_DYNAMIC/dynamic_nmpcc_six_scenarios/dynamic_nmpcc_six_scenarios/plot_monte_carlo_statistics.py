"""Plot S6 paired-seed distributions; bootstrap intervals are read from paired_statistics.csv."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--output",default=None); a=p.parse_args(); path=Path(a.csv)
    out=Path(a.output) if a.output else path.parent/"monte_carlo_figures"; out.mkdir(parents=True,exist_ok=True)
    with path.open(encoding="utf-8-sig") as f: rows=[r for r in csv.DictReader(f) if r.get("scenario")=="S6_RANDOM_MONTE_CARLO"]
    methods=sorted({r["method"] for r in rows}); metrics=("min_distance_L_m","safe_violation_ratio","target_error_rms_m","detour_ratio_L","prediction_rmse_m","solve_time_p95_s")
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,metric in zip(axes.ravel(),metrics):
        values=[[float(r[metric]) for r in rows if r.get("method")==m and r.get(metric) not in (None,"")] for m in methods]
        valid=[(m,v) for m,v in zip(methods,values) if v]
        if valid: ax.boxplot([v for _,v in valid],tick_labels=[m for m,_ in valid],showmeans=True); ax.tick_params(axis="x",rotation=45,labelsize=6)
        ax.set_title(metric); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/"s6_monte_carlo_boxplots.png",dpi=240); fig.savefig(out/"s6_monte_carlo_boxplots.pdf"); plt.close(fig)

if __name__=="__main__": main()
