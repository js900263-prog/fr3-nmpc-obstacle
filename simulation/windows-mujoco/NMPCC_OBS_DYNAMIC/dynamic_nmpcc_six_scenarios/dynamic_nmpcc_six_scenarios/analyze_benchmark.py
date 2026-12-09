"""Aggregate completed summary.json files and create paired method statistics."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

METRICS=("min_distance_L_m","min_distance_R_m","safe_violation_ratio","min_ttc_s",
         "target_error_rms_m","detour_ratio_L","detour_ratio_R","relative_error_rms_m",
         "torque_delta_rms_Nm","prediction_rmse_m","solve_time_p95_s","deadline_miss_ratio")

def summaries(root: Path):
    rows=[]
    for path in root.rglob("summary.json"):
        try:
            row=json.loads(path.read_text(encoding="utf-8")); row["summary_path"]=str(path); rows.append(row)
        except (OSError,json.JSONDecodeError): pass
    return rows

def write_csv(path, rows):
    fields=sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)

def paired(rows):
    output=[]; by={(r.get("scenario"),r.get("random_seed"),r.get("method"),r.get("predictor",{}).get("name") if isinstance(r.get("predictor"),dict) else None):r for r in rows}
    methods=sorted({r.get("method") for r in rows if r.get("method")})
    keys=sorted({(r.get("scenario"),r.get("random_seed")) for r in rows})
    for a,b in zip(methods,methods[1:]):
        for metric in METRICS:
            diffs=[]
            for scenario,seed in keys:
                ra=next((r for k,r in by.items() if k[0]==scenario and k[1]==seed and k[2]==a),None)
                rb=next((r for k,r in by.items() if k[0]==scenario and k[1]==seed and k[2]==b),None)
                if ra and rb and ra.get(metric) is not None and rb.get(metric) is not None:
                    diffs.append(float(rb[metric])-float(ra[metric]))
            if diffs:
                rng=np.random.default_rng(20261111); values=np.asarray(diffs)
                boot=np.array([np.mean(rng.choice(values,len(values),replace=True)) for _ in range(2000)])
                output.append({"method_a":a,"method_b":b,"metric":metric,"paired_n":len(values),
                    "mean_b_minus_a":float(np.mean(values)),"median_b_minus_a":float(np.median(values)),
                    "bootstrap_ci95_low":float(np.quantile(boot,.025)),"bootstrap_ci95_high":float(np.quantile(boot,.975))})
    return output

def main():
    p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--output",default=None); args=p.parse_args()
    root=Path(args.root); out=Path(args.output) if args.output else root/"analysis"; out.mkdir(parents=True,exist_ok=True)
    rows=summaries(root); write_csv(out/"integrated_results.csv",rows); write_csv(out/"paired_statistics.csv",paired(rows))
    failures=[r for r in rows if r.get("termination")!="completed"]
    write_csv(out/"failed_runs.csv",failures)
    report={"summary_files":len(rows),"completed":len(rows)-len(failures),"failed_or_incomplete":len(failures),"root":str(root.resolve())}
    (out/"analysis_manifest.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
