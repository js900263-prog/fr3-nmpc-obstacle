"""run_logs.npz를 논문 점검용 그래프와 실패 진단표로 변환한다."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def savefig(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def nearest_index(times, value):
    return min(int(np.searchsorted(times, value)), len(times) - 1)


def analyze_run(npz_path: Path) -> dict:
    run_dir = npz_path.parent
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    z = np.load(npz_path, allow_pickle=True)
    summary = load_summary(run_dir)
    t = np.asarray(z["time"], dtype=float)
    if not len(t):
        return summary

    distance = np.asarray(z["distance"], dtype=float)
    d_arm = distance.min(axis=2)
    d_safe = float(np.asarray(z["d_safe"]).reshape(-1)[0])
    d_inf = float(np.asarray(z["d_inf"]).reshape(-1)[0])
    dpref = np.asarray(z["d_pref_control"], dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, d_arm[:, 0], label="Left min surface clearance")
    ax.plot(t, d_arm[:, 1], label="Right min surface clearance")
    if dpref.ndim == 2 and len(dpref) == len(t):
        ax.plot(t, dpref[:, 0], "--", alpha=.65, label="Left Dpref")
        ax.plot(t, dpref[:, 1], "--", alpha=.65, label="Right Dpref")
    ax.axhline(d_safe, color="red", label=f"Dsafe={d_safe:.3f} m")
    ax.axhline(d_inf, color="orange", linestyle=":", label=f"Dinfluence={d_inf:.3f} m")
    ax.set(xlabel="Simulation time [s]", ylabel="Clearance [m]", title="Safety clearance and preferred distance")
    ax.grid(True, alpha=.25); ax.legend(ncol=2)
    savefig(out / "01_safety_clearance.png")

    p_obs = np.asarray(z["p_obs"], dtype=float)
    v_obs = np.asarray(z["v_obs"], dtype=float)
    pred_rmse = np.asarray(z["prediction_rmse"], dtype=float)
    pred_max = np.asarray(z["prediction_max"], dtype=float)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t, p_obs[:, 0], label="x"); axes[0].plot(t, p_obs[:, 1], label="y"); axes[0].plot(t, p_obs[:, 2], label="z")
    axes[0].set_ylabel("Obstacle position [m]"); axes[0].legend(ncol=3); axes[0].grid(True, alpha=.25)
    axes[1].plot(t, np.linalg.norm(v_obs, axis=1), color="tab:purple")
    axes[1].set_ylabel("Obstacle speed [m/s]"); axes[1].grid(True, alpha=.25)
    axes[2].plot(t, pred_rmse, label="CV prediction RMSE"); axes[2].plot(t, pred_max, label="CV prediction max")
    axes[2].set(xlabel="Simulation time [s]", ylabel="Prediction error [m]"); axes[2].legend(); axes[2].grid(True, alpha=.25)
    fig.suptitle("Obstacle motion and prediction mismatch")
    savefig(out / "02_obstacle_prediction.png")

    target = np.asarray(z["target_error"], dtype=float)
    rel = np.linalg.norm(np.asarray(z["relative_error"], dtype=float), axis=1)
    rel_v = np.linalg.norm(np.asarray(z["relative_velocity"], dtype=float), axis=1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, target[:, 0], label="Left target error"); axes[0].plot(t, target[:, 1], label="Right target error")
    axes[0].axhline(.02, color="green", linestyle="--", label="Completion threshold")
    axes[0].set_ylabel("Target error [m]"); axes[0].legend(); axes[0].grid(True, alpha=.25)
    axes[1].plot(t, rel, label="Relative-position error"); axes[1].plot(t, rel_v, label="Relative-speed error")
    axes[1].set(xlabel="Simulation time [s]", ylabel="Norm"); axes[1].legend(); axes[1].grid(True, alpha=.25)
    fig.suptitle("Task tracking and dual-arm cooperation")
    savefig(out / "03_task_cooperation.png")

    solve_t = np.asarray(z["solve_time"], dtype=float)
    solve_dt = np.asarray(z["solve_solve_time"], dtype=float)
    solve_ok = np.asarray(z["solve_success"], dtype=bool)
    period = float(summary.get("solve_period_s", .016))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(solve_t, 1000 * solve_dt, label="IPOPT solve time")
    axes[0].axhline(1000 * period, color="red", label=f"Deadline {1000*period:.1f} ms")
    if np.any(~solve_ok):
        axes[0].scatter(solve_t[~solve_ok], 1000 * solve_dt[~solve_ok], color="black", marker="x", label="Rejected solve")
    axes[0].set_ylabel("Solve time [ms]"); axes[0].legend(); axes[0].grid(True, alpha=.25)
    axes[1].step(solve_t, np.cumsum(~solve_ok), where="post", color="tab:red")
    axes[1].set(xlabel="Simulation time [s]", ylabel="Cumulative failures"); axes[1].grid(True, alpha=.25)
    fig.suptitle("Solver health")
    savefig(out / "04_solver_health.png")

    tau = np.asarray(z["tau"], dtype=float)
    qdot = np.asarray(z["qdot"], dtype=float)
    dtau = np.vstack([np.zeros((1, tau.shape[1])), np.diff(tau, axis=0)])
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(t, np.max(np.abs(tau), axis=1)); axes[0].set_ylabel("max |torque| [Nm]"); axes[0].grid(True, alpha=.25)
    axes[1].plot(t, np.max(np.abs(dtau), axis=1)); axes[1].set_ylabel("max |delta torque| [Nm]"); axes[1].grid(True, alpha=.25)
    axes[2].plot(t, np.max(np.abs(qdot), axis=1)); axes[2].set(xlabel="Simulation time [s]", ylabel="max |qdot| [rad/s]"); axes[2].grid(True, alpha=.25)
    fig.suptitle("Control effort and smoothness")
    savefig(out / "05_control_effort.png")

    if "joint_limit_margin" in z.files:
        jm = np.asarray(z["joint_limit_margin"], dtype=float).min(axis=1)
        vm = np.asarray(z["velocity_limit_margin"], dtype=float).min(axis=1)
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(t, jm); axes[0].axhline(0, color="red"); axes[0].set_ylabel("Joint margin [rad]"); axes[0].grid(True, alpha=.25)
        axes[1].plot(t, vm); axes[1].axhline(0, color="red"); axes[1].set(xlabel="Simulation time [s]", ylabel="Velocity margin [rad/s]"); axes[1].grid(True, alpha=.25)
        fig.suptitle("State-bound margins (negative means initial-state infeasibility)")
        savefig(out / "06_state_bound_margins.png")

    costs = np.asarray(z["solve_costs"], dtype=float)
    names = [str(value) for value in z["cost_names"]]
    good_cost = solve_ok & np.isfinite(costs).all(axis=1)
    if np.any(good_cost):
        means = np.mean(costs[good_cost], axis=0)
        order = np.argsort(means)[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh([names[i] for i in order][::-1], means[order][::-1])
        ax.set(xlabel="Mean accumulated cost", title="Objective cost contribution (successful solves)")
        ax.grid(True, axis="x", alpha=.25)
        savefig(out / "07_cost_breakdown.png")

    failures = np.where(~solve_ok)[0]
    lines = ["# 자동 진단", "", f"- termination: `{summary.get('termination', 'unknown')}`",
             f"- solver success rate: `{summary.get('solver_success_rate')}`",
             f"- deadline miss ratio: `{summary.get('deadline_miss_ratio')}`",
             f"- minimum left/right clearance: `{summary.get('min_distance_L_m')}` / `{summary.get('min_distance_R_m')}` m",
             f"- safe violation ratio: `{summary.get('safe_violation_ratio')}`", ""]
    if len(failures):
        lines += ["## 실패 시점 상태", "", "| time | status | obstacle speed | min clearance | target L/R | Dpref L/R | joint margin |", "|---:|---|---:|---:|---|---|---:|"]
        for index in failures[:12]:
            sample = nearest_index(t, solve_t[index])
            status = str(z["solve_status"][index]).replace("|", "/")
            margin = float(np.min(z["joint_limit_margin"][sample])) if "joint_limit_margin" in z.files else float("nan")
            lines.append(f"| {solve_t[index]:.3f} | {status} | {np.linalg.norm(v_obs[sample]):.4f} | {distance[sample].min():.4f} | {target[sample,0]:.4f}/{target[sample,1]:.4f} | {dpref[sample,0]:.4f}/{dpref[sample,1]:.4f} | {margin:.5f} |")
        lines += ["", "장애물 속도가 0이고 clearance가 Dsafe보다 충분히 큰 시점의 실패라면 장애물 기하학보다 상태 경계, local linear model, warm start 또는 목적함수 conditioning을 먼저 의심해야 합니다."]
    else:
        lines += ["실패한 solve가 없습니다."]
    (out / "diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root")
    args = parser.parse_args()
    root = Path(args.result_root)
    rows = []
    for npz in sorted(root.rglob("run_logs.npz")):
        summary = analyze_run(npz)
        summary["run_directory"] = str(npz.parent.resolve())
        rows.append(summary)
        print("[ANALYZED]", npz.parent)
    if rows:
        fields = sorted({key for row in rows for key in row})
        with (root / "focus_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
        print("[SUMMARY]", (root / "focus_metrics.csv").resolve())


if __name__ == "__main__":
    main()
