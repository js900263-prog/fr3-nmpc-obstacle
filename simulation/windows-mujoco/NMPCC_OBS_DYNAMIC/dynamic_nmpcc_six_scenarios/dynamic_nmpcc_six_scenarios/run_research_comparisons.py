"""요청된 10개 연구비교를 동일 설정으로 실행하고 paired 차이를 저장한다.

기본은 논문용 수치 실행(headless)이다. --visible을 주면 MuJoCo 창을 띄운다.
완료된 summary.json은 재사용하며 --rerun-failed일 때만 실패 run을 다시 푼다.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class RunSpec:
    label: str
    scenario: str
    method: str
    predictor: str = "auto"
    pass_behind: str = "off"
    seed: int = 20261003


COMPARISONS = {
    "C01_M1_vs_M2_prediction": (
        RunSpec("M1", "S2_SMALL_FAST", "M1_CURRENT_SNAPSHOT"),
        RunSpec("M2", "S2_SMALL_FAST", "M2_CV_STATIC_PREF")),
    "C02_M2_vs_M4_dynamic_dpref": (
        RunSpec("M2", "S2_SMALL_FAST", "M2_CV_STATIC_PREF"),
        RunSpec("M4", "S2_SMALL_FAST", "M4_NO_RV_ABLATION")),
    "C03_M3_vs_M4_rv_ablation": (
        RunSpec("M3", "S2_SMALL_FAST", "M3_V3_FULL_HELD"),
        RunSpec("M4", "S2_SMALL_FAST", "M4_NO_RV_ABLATION")),
    "C04_M4_vs_M5_horizon_risk": (
        RunSpec("M4", "S2_SMALL_FAST", "M4_NO_RV_ABLATION"),
        RunSpec("M5", "S2_SMALL_FAST", "M5_HORIZON_RISK")),
    "C05_S1_vs_S2_speed": (
        RunSpec("S1", "S1_SMALL_SLOW", "M4_NO_RV_ABLATION"),
        RunSpec("S2", "S2_SMALL_FAST", "M4_NO_RV_ABLATION")),
    "C06_S1_vs_S3_size": (
        RunSpec("S1", "S1_SMALL_SLOW", "M4_NO_RV_ABLATION"),
        RunSpec("S3", "S3_LARGE_SLOW", "M4_NO_RV_ABLATION")),
    "C07_S2_vs_S4_fast_size": (
        RunSpec("S2", "S2_SMALL_FAST", "M4_NO_RV_ABLATION"),
        RunSpec("S4", "S4_LARGE_FAST", "M4_NO_RV_ABLATION")),
    "C08_S5_CV_vs_CA": (
        RunSpec("CV", "S5_STOP_AND_GO", "M4_NO_RV_ABLATION", "constant_velocity"),
        RunSpec("CA", "S5_STOP_AND_GO", "M4_NO_RV_ABLATION", "constant_acceleration")),
    "C09_S6_CV_vs_CA": (
        RunSpec("CV", "S6_RANDOM_MONTE_CARLO", "M4_NO_RV_ABLATION", "constant_velocity"),
        RunSpec("CA", "S6_RANDOM_MONTE_CARLO", "M4_NO_RV_ABLATION", "constant_acceleration")),
    "C10_pass_behind_off_vs_on": (
        RunSpec("OFF", "S2_SMALL_FAST", "M4_NO_RV_ABLATION", "auto", "off"),
        RunSpec("ON", "S2_SMALL_FAST", "M4_NO_RV_ABLATION", "auto", "on")),
}

COMPARISON_MEANINGS = {
    "C01_M1_vs_M2_prediction": "미래 위치 CV 예측 효과",
    "C02_M2_vs_M4_dynamic_dpref": "요청 표 기준 동적 D_pref 효과(단, M4는 Rv도 제거하므로 단독효과 해석 주의)",
    "C03_M3_vs_M4_rv_ablation": "Rv 필요성·중복성",
    "C04_M4_vs_M5_horizon_risk": "horizon 단계별 위험 재계산 효과",
    "C05_S1_vs_S2_speed": "장애물 속도 영향",
    "C06_S1_vs_S3_size": "장애물 크기 영향",
    "C07_S2_vs_S4_fast_size": "빠른 조건에서 크기 영향",
    "C08_S5_CV_vs_CA": "정지·재출발 모델 불일치",
    "C09_S6_CV_vs_CA": "랜덤 가속도 예측 효과",
    "C10_pass_behind_off_vs_on": "장애물 뒤쪽 회피 효과",
}

METRICS = (
    "min_distance_L_m", "min_distance_R_m", "safe_violation_ratio", "min_ttc_s",
    "target_error_rms_m", "final_target_error_L_m", "final_target_error_R_m",
    "detour_ratio_L", "detour_ratio_R", "task_completion_time_s",
    "relative_error_rms_m", "torque_delta_rms_Nm", "prediction_rmse_m",
    "front_side_exposure_ratio", "behind_side_passage_ratio",
    "solve_time_p95_s", "deadline_miss_ratio", "solver_success_rate",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--seconds", type=float, default=None,
                        help="smoke용 공통 시간. 생략하면 시나리오 권장시간")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def flatten(summary, comparison, spec, run_dir):
    row = {key: value for key, value in summary.items()
           if not isinstance(value, (dict, list, tuple))}
    row.update(comparison=comparison, variant=spec.label,
               comparison_meaning=COMPARISON_MEANINGS[comparison],
               predictor_requested=spec.predictor,
               pass_behind_requested=spec.pass_behind, run_dir=str(run_dir))
    return row


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main():
    args = parse_args()
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(args.output or f"research_comparisons_{tag}")
    root.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("run_step3.py")
    rows, manifest = [], []

    for comparison, pair in COMPARISONS.items():
        for spec in pair:
            variant_name = (f"{spec.label}__{spec.scenario}__{spec.method}__"
                            f"{spec.predictor}__pass_{spec.pass_behind}")
            run_dir = root / comparison / variant_name
            summary_path = run_dir / "summary.json"
            existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
            completed = existing and existing.get("termination") == "completed"
            if completed or (existing and not args.rerun_failed):
                rows.append(flatten(existing, comparison, spec, run_dir))
                manifest.append({"comparison": comparison, "variant": spec.label,
                                 "meaning": COMPARISON_MEANINGS[comparison],
                                 "state": existing.get("termination"), "reused": True})
                continue

            command = [sys.executable, str(runner), "--xml", args.xml,
                       "--scenario", spec.scenario, "--method", spec.method,
                       "--predictor", spec.predictor, "--pass-behind", spec.pass_behind,
                       "--seed", str(spec.seed), "--geometry", "surface",
                       "--output", str(run_dir)]
            if not args.visible: command.append("--headless")
            if args.seconds is not None: command += ["--seconds", str(args.seconds)]
            print("\n[COMPARISON RUN]", " ".join(command), flush=True)
            if args.dry_run:
                manifest.append({"comparison": comparison, "variant": spec.label,
                                 "meaning": COMPARISON_MEANINGS[comparison],
                                 "state": "planned", "command": command})
                continue
            completed_process = subprocess.run(command, check=False)
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                rows.append(flatten(summary, comparison, spec, run_dir))
                state = summary.get("termination", "unknown")
            else:
                state = "missing_summary"
            manifest.append({"comparison": comparison, "variant": spec.label,
                             "meaning": COMPARISON_MEANINGS[comparison],
                             "state": state, "return_code": completed_process.returncode})

    differences = []
    for comparison, pair in COMPARISONS.items():
        selected = [row for row in rows if row["comparison"] == comparison]
        by_label = {row["variant"]: row for row in selected}
        if not all(spec.label in by_label for spec in pair): continue
        first, second = (by_label[pair[0].label], by_label[pair[1].label])
        for metric in METRICS:
            a, b = first.get(metric), second.get(metric)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                differences.append({"comparison": comparison,
                    "comparison_meaning": COMPARISON_MEANINGS[comparison],
                    "variant_a": pair[0].label, "variant_b": pair[1].label,
                    "metric": metric, "value_a": a, "value_b": b,
                    "difference_b_minus_a": b - a})

    write_csv(root / "comparison_results.csv", rows)
    write_csv(root / "comparison_differences.csv", differences)
    (root / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Saved] {root.resolve()}")


if __name__ == "__main__":
    main()
