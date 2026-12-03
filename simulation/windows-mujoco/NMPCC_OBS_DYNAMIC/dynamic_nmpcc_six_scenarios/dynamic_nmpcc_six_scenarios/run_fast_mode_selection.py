r"""Dynamic NMPCC 모드 선택을 위한 빠른 선별 실험 실행기.

이 파일을 run_step3.py, config.py, benchmark_scenarios.py와 같은 폴더에 둔다.

기본 선별 행렬
--------------
1. S2/S4/S5: M1~M5를 모두 1회 실행 (15 runs)
2. S6: M2/M4/M5를 같은 seed 5개로 paired 실행 (15 runs)
3. summary.json을 모아 CSV, 방법별 집계표, 두 종류의 순위를 생성

실행 예시 (PowerShell)
----------------------
python .\run_fast_mode_selection.py `
  --xml "C:\...\dual_panda_same_direction_torque.xml" `
  --output ".\results\mode_selection" `
  --s6-seeds 5 `
  --keep-going

주의: 이 스크립트의 점수는 최종 논문 통계가 아니라 '다음에 집중할 모드'를
빠르게 고르는 선별 도구다. 안전 위반/충돌/solver 실패는 점수보다 우선한다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import config
from benchmark_scenarios import METHODS, SCENARIOS


ALL_METHODS = [
    "M1_CURRENT_SNAPSHOT",
    "M2_CV_STATIC_PREF",
    "M3_V3_FULL_HELD",
    "M4_NO_RV_ABLATION",
    "M5_HORIZON_RISK",
]
FINALISTS = [
    "M2_CV_STATIC_PREF",
    "M4_NO_RV_ABLATION",
    "M5_HORIZON_RISK",
]
STRESS_SCENARIOS = [
    "S2_SMALL_FAST",
    "S4_LARGE_FAST",
    "S5_STOP_AND_GO",
]

# 각 열은 0~1로 min-max 정규화한 뒤 가중합한다.
# clearance/TTC는 클수록 좋고, 나머지는 작을수록 좋다.
SCORE_PROFILES = {
    "balanced": {
        "worst_clearance_m": 0.20,
        "min_ttc_s": 0.15,
        "mean_detour_ratio": 0.20,
        "target_error_rms_m": 0.10,
        "torque_delta_rms_Nm": 0.15,
        "solve_time_p95_s": 0.10,
        "deadline_miss_ratio": 0.10,
    },
    "safety_first": {
        "worst_clearance_m": 0.35,
        "min_ttc_s": 0.25,
        "mean_detour_ratio": 0.12,
        "target_error_rms_m": 0.08,
        "torque_delta_rms_Nm": 0.08,
        "solve_time_p95_s": 0.06,
        "deadline_miss_ratio": 0.06,
    },
}
BENEFIT_METRICS = {"worst_clearance_m", "min_ttc_s"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", required=True, help="dual Panda MuJoCo XML 경로")
    parser.add_argument("--output", default="results/mode_selection")
    parser.add_argument("--s6-seeds", type=int, default=5,
                        help="S6 paired seed 수. 빠른 선별은 3~5 권장")
    parser.add_argument("--base-seed", type=int, default=20261003)
    parser.add_argument("--geometry", choices=("surface", "center"), default="surface")
    parser.add_argument("--plots", action="store_true",
                        help="모든 run PNG 생성. 빠른 실행에서는 생략 권장")
    parser.add_argument("--keep-going", action="store_true",
                        help="한 run이 실패해도 다음 run 계속 실행")
    parser.add_argument("--rerun", action="store_true",
                        help="기존 summary.json이 있어도 다시 실행")
    parser.add_argument("--dry-run", action="store_true",
                        help="실행 명령만 출력")
    parser.add_argument("--include-easy", action="store_true",
                        help="S1_SMALL_SLOW와 S3_LARGE_SLOW도 M1~M5 실행")
    parser.add_argument("--full-s6", action="store_true",
                        help="S6에서도 M1~M5 전체 실행")
    args = parser.parse_args()
    if args.s6_seeds < 1:
        parser.error("--s6-seeds must be at least 1")
    return args


def finite(value, default=float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def enrich(summary: dict) -> dict:
    row = dict(summary)
    left = finite(row.get("min_distance_L_m"))
    right = finite(row.get("min_distance_R_m"))
    detour_l = finite(row.get("detour_ratio_L"))
    detour_r = finite(row.get("detour_ratio_R"))
    row["worst_clearance_m"] = min(left, right)
    row["mean_detour_ratio"] = statistics.fmean([detour_l, detour_r])
    row["hard_fail"] = int(
        row.get("termination") != "completed"
        or finite(row.get("collision_ratio"), 1.0) > 0.0
        or finite(row.get("safe_violation_ratio"), 1.0) > 0.0
        or finite(row.get("solver_success_rate"), 0.0) < 0.99
        or finite(row.get("fallback_ratio"), 1.0) > 0.0
    )
    return row


def config_snapshot() -> dict:
    config_path = Path(config.__file__).resolve()
    return {
        "config_file": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "python": sys.version,
        "D_SAFE": config.D_SAFE,
        "D_INFLUENCE": config.D_INFLUENCE,
        "D_PREF_MIN": config.D_PREF_MIN,
        "D_PREF_MAX": config.D_PREF_MAX,
        "STATIC_PREF_CAP": config.STATIC_PREF_CAP,
        "M_DISTANCE": config.M_DISTANCE,
        "M_VELOCITY": config.M_VELOCITY,
        "M_TTC": config.M_TTC,
        "OBS_WEIGHT": config.OBS_WEIGHT,
        "MPC_N": config.MPC_N,
        "MPC_DT": config.MPC_DT,
        "SOLVE_EVERY": config.SOLVE_EVERY,
    }


def experiment_matrix(args):
    scenarios = list(STRESS_SCENARIOS)
    if args.include_easy:
        scenarios = ["S1_SMALL_SLOW", *scenarios, "S3_LARGE_SLOW"]
    for scenario in scenarios:
        seed = args.base_seed
        for method in ALL_METHODS:
            yield scenario, method, seed

    s6_methods = ALL_METHODS if args.full_s6 else FINALISTS
    for index in range(args.s6_seeds):
        seed = args.base_seed + index
        for method in s6_methods:
            yield "S6_RANDOM_MONTE_CARLO", method, seed


def run_one(args, runner: Path, output_root: Path,
            scenario: str, method: str, seed: int):
    run_dir = output_root / scenario / f"seed_{seed}" / method
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and not args.rerun:
        print(f"[RESUME] {scenario} / {method} / seed={seed}")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    duration = SCENARIOS[scenario].recommended_duration_s
    command = [
        sys.executable, str(runner),
        "--xml", args.xml,
        "--headless",
        "--scenario", scenario,
        "--method", method,
        "--geometry", args.geometry,
        "--seed", str(seed),
        "--seconds", str(duration),
        "--output", str(run_dir),
    ]
    if not args.plots:
        command.append("--no-plots")

    print("\n[RUN]", subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return None
    completed = subprocess.run(command, check=False)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["process_return_code"] = completed.returncode
        return summary
    if not args.keep_going:
        raise RuntimeError(f"summary missing: {scenario}/{method}/seed={seed}")
    return {
        "scenario": scenario,
        "method": method,
        "random_seed": seed,
        "termination": "missing_summary",
        "process_return_code": completed.returncode,
    }


def write_csv(path: Path, rows: list[dict]):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalized_scores(rows: list[dict]) -> list[dict]:
    # 같은 scenario/seed 안에서만 방법을 비교해 난이도 차이를 제거한다.
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("scenario"), row.get("random_seed"))].append(row)

    result = []
    all_metrics = sorted({m for profile in SCORE_PROFILES.values() for m in profile})
    for (scenario, seed), group in groups.items():
        bounds = {}
        for metric in all_metrics:
            values = [finite(row.get(metric)) for row in group if not row["hard_fail"]]
            values = [value for value in values if math.isfinite(value)]
            bounds[metric] = (min(values), max(values)) if values else (0.0, 0.0)

        for row in group:
            scored = {
                "scenario": scenario,
                "random_seed": seed,
                "method": row["method"],
                "hard_fail": row["hard_fail"],
            }
            for profile_name, weights in SCORE_PROFILES.items():
                if row["hard_fail"]:
                    scored[f"{profile_name}_score"] = 0.0
                    continue
                score = 0.0
                for metric, weight in weights.items():
                    value = finite(row.get(metric))
                    low, high = bounds[metric]
                    if not math.isfinite(value) or high <= low:
                        normalized = 0.5
                    else:
                        normalized = (value - low) / (high - low)
                        if metric not in BENEFIT_METRICS:
                            normalized = 1.0 - normalized
                    score += weight * normalized
                scored[f"{profile_name}_score"] = score
            result.append(scored)
    return result


def aggregate(rows: list[dict], scores: list[dict]) -> list[dict]:
    score_groups = defaultdict(list)
    for score in scores:
        score_groups[score["method"]].append(score)
    row_groups = defaultdict(list)
    for row in rows:
        row_groups[row["method"]].append(row)

    result = []
    metrics = [
        "worst_clearance_m", "min_ttc_s", "mean_detour_ratio",
        "target_error_rms_m", "torque_delta_rms_Nm",
        "solve_time_p95_s", "deadline_miss_ratio",
    ]
    for method, group in row_groups.items():
        item = {
            "method": method,
            "run_count": len(group),
            "hard_fail_count": sum(int(row["hard_fail"]) for row in group),
        }
        for metric in metrics:
            values = [finite(row.get(metric)) for row in group]
            values = [value for value in values if math.isfinite(value)]
            item[f"{metric}_mean"] = statistics.fmean(values) if values else ""
            if metric in BENEFIT_METRICS:
                item[f"{metric}_worst"] = min(values) if values else ""
            else:
                item[f"{metric}_worst"] = max(values) if values else ""
        for profile in SCORE_PROFILES:
            values = [score[f"{profile}_score"] for score in score_groups[method]]
            item[f"{profile}_score_mean"] = statistics.fmean(values)
        result.append(item)

    result.sort(key=lambda row: (
        row["hard_fail_count"],
        -row["balanced_score_mean"],
    ))
    for rank, row in enumerate(result, start=1):
        row["balanced_rank"] = rank
    safety_order = sorted(result, key=lambda row: (
        row["hard_fail_count"],
        -row["safety_first_score_mean"],
    ))
    for rank, row in enumerate(safety_order, start=1):
        row["safety_first_rank"] = rank
    return result


def print_report(aggregate_rows: list[dict]):
    print("\n" + "=" * 78)
    print("FAST MODE-SELECTION RESULT (screening only)")
    print("=" * 78)
    print(f"{'method':28s} {'fail':>4s} {'balanced':>10s} {'safe-first':>10s}")
    for row in aggregate_rows:
        print(
            f"{row['method']:28s} {row['hard_fail_count']:4d} "
            f"{row['balanced_score_mean']:10.3f} "
            f"{row['safety_first_score_mean']:10.3f}"
        )
    feasible = [row for row in aggregate_rows if row["hard_fail_count"] == 0]
    if feasible:
        balanced = max(feasible, key=lambda row: row["balanced_score_mean"])
        safety = max(feasible, key=lambda row: row["safety_first_score_mean"])
        print(f"\n[BALANCED CANDIDATE]    {balanced['method']}")
        print(f"[SAFETY-FIRST CANDIDATE] {safety['method']}")
        if balanced["method"] == safety["method"]:
            print("[SCREENING DECISION] 두 프로파일의 후보가 같습니다.")
        else:
            print("[SCREENING DECISION] 후보가 다릅니다. 논문 주장을 안전 우선으로 "
                  "둘지 효율 균형으로 둘지 결정해야 합니다.")
    else:
        print("\n[SCREENING DECISION] 모든 방법에서 hard failure가 발생했습니다.")


def main():
    args = parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    snapshot = config_snapshot()
    (root / "experiment_config_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[CONFIG]", json.dumps(snapshot, ensure_ascii=False, indent=2))
    print("\n주의: 이전 결과의 D_SAFE와 위 D_SAFE가 다르면 이전 결과와 직접 합치지 마세요.")

    runner = Path(__file__).with_name("run_step3.py")
    if not runner.exists():
        raise FileNotFoundError(f"run_step3.py를 찾을 수 없습니다: {runner}")

    matrix = list(experiment_matrix(args))
    print(f"\n[MATRIX] {len(matrix)} runs")
    rows = []
    for scenario, method, seed in matrix:
        summary = run_one(args, runner, root, scenario, method, seed)
        if summary is not None:
            rows.append(enrich(summary))

    if args.dry_run:
        print(f"\n[DRY RUN COMPLETE] {len(matrix)} commands")
        return

    raw_csv = root / "mode_selection_runs.csv"
    write_csv(raw_csv, rows)
    scores = normalized_scores(rows)
    score_csv = root / "mode_selection_scores_by_run.csv"
    write_csv(score_csv, scores)
    aggregate_rows = aggregate(rows, scores)
    aggregate_csv = root / "mode_selection_ranking.csv"
    write_csv(aggregate_csv, aggregate_rows)
    print_report(aggregate_rows)
    print(f"\n[SAVED] {raw_csv}")
    print(f"[SAVED] {score_csv}")
    print(f"[SAVED] {aggregate_csv}")


if __name__ == "__main__":
    main()
