"""6개 시나리오를 동일 조건으로 실행하고 하나의 CSV로 합친다.

예:
  python run_benchmark_matrix.py --xml ".../dual_panda_same_direction_torque.xml" --preset smoke --dry-run
  python run_benchmark_matrix.py --xml ".../dual_panda_same_direction_torque.xml" --preset paper --keep-going

paper preset은 결정론 시나리오 5개를 각 1회, random 시나리오를 방법별
동일한 30개 seed로 실행한다. 공정한 solver-time 측정을 위해 기본은 직렬 실행이다.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from benchmark_scenarios import METHODS, SCENARIOS


ALL_METHODS = list(METHODS)
DETERMINISTIC = [name for name in SCENARIOS if name != "S6_RANDOM_MONTE_CARLO"]

PRESETS = {
    "smoke": {
        "scenarios": ["S2_SMALL_FAST", "S4_LARGE_FAST"],
        "methods": ["M1_CURRENT_SNAPSHOT", "M3_V3_FULL_HELD", "M5_HORIZON_RISK"],
    },
    "deterministic": {"scenarios": DETERMINISTIC, "methods": ALL_METHODS},
    "random": {"scenarios": ["S6_RANDOM_MONTE_CARLO"], "methods": ALL_METHODS},
    "paper": {"scenarios": list(SCENARIOS), "methods": ALL_METHODS},
}


def parse_args():
    """다중 시나리오/방법/seed 실행행렬의 명령행 옵션을 해석한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    parser.add_argument("--geometry", choices=("center", "surface"), default="surface")
    parser.add_argument("--output", default="benchmark_results_6_scenarios")
    parser.add_argument("--predictor", choices=("auto","current_hold","constant_velocity",
                                                "constant_acceleration","oracle"), default="auto")
    parser.add_argument("--allow-oracle-diagnostic", action="store_true")
    parser.add_argument("--pass-behind", choices=("config","on","off"), default="config")
    parser.add_argument("--seconds-override", type=float, default=None)
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--plots", action="store_true",
                        help="모든 run의 PNG 생성(대규모 paper 실험에서는 느림)")
    parser.add_argument("--random-runs", type=int, default=30,
                        help="S6에 사용할 paired seeds 수")
    parser.add_argument("--deterministic-repeats", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=20261003)
    args = parser.parse_args()
    if args.random_runs < 1 or args.deterministic_repeats < 1:
        parser.error("repeat counts must be at least 1")
    return args


def flatten_summary(summary: dict) -> dict:
    """summary JSON을 CSV 한 행으로 저장 가능한 scalar 사전으로 평탄화한다."""
    return {
        key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else value)
        for key, value in summary.items()
    }


def paired_seeds(scenario_name: str, args) -> list[int]:
    """랜덤 시나리오에만 공정한 paired Monte-Carlo seed 목록을 제공한다."""
    count = (args.random_runs if scenario_name == "S6_RANDOM_MONTE_CARLO"
             else args.deterministic_repeats)
    return [args.base_seed + index for index in range(count)]


def build_command(script: Path, args, scenario_name: str,
                  method_name: str, seed: int, run_dir: Path) -> list[str]:
    """한 실험 셀을 실행할 run_step3 subprocess 명령을 조립한다."""
    scenario = SCENARIOS[scenario_name]
    command = [
        sys.executable, str(script), "--xml", args.xml, "--headless",
        "--scenario", scenario_name, "--method", method_name,
        "--geometry", args.geometry, "--seed", str(seed),
        "--seconds", str(args.seconds_override or scenario.recommended_duration_s),
        "--output", str(run_dir),
        "--predictor", args.predictor, "--pass-behind", args.pass_behind,
    ]
    if args.allow_oracle_diagnostic:
        command.append("--allow-oracle-diagnostic")
    if not args.plots:
        command.append("--no-plots")
    return command


def main():
    """실험행렬을 직렬 실행하고 각 결과 summary를 통합 CSV로 저장한다."""
    args = parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    script = Path(__file__).with_name("run_step3.py")
    matrix = PRESETS[args.preset]
    command_count = 0
    manifest = []

    for scenario_name in matrix["scenarios"]:
        # 같은 seed 목록을 method loop 바깥에서 만든다: paired Monte-Carlo.
        for seed_index, seed in enumerate(paired_seeds(scenario_name, args)):
            for method_name in matrix["methods"]:
                command_count += 1
                run_dir = root / scenario_name / f"seed_{seed}" / method_name
                command = build_command(script, args, scenario_name, method_name, seed, run_dir)
                summary_path = run_dir / "summary.json"
                existing = None
                if summary_path.exists():
                    existing = json.loads(summary_path.read_text(encoding="utf-8"))
                complete = existing and existing.get("termination") == "completed"
                if complete or (existing and not args.rerun_failed):
                    print("\n[SKIP existing]", run_dir, flush=True)
                    existing.update(seed_index=seed_index, process_return_code=0, resumed_skip=True)
                    rows.append(flatten_summary(existing))
                    manifest.append({"scenario":scenario_name,"method":method_name,"seed":seed,
                                     "state":"completed" if complete else "failed_existing",
                                     "run_dir":str(run_dir)})
                    continue
                print("\n[RUN]", " ".join(command), flush=True)
                if args.dry_run:
                    manifest.append({"scenario":scenario_name,"method":method_name,"seed":seed,
                                     "state":"planned","command":command,"run_dir":str(run_dir)})
                    continue
                completed = subprocess.run(command, check=False)
                if summary_path.exists():
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    summary.update(seed_index=seed_index, process_return_code=completed.returncode)
                    rows.append(flatten_summary(summary))
                    manifest.append({"scenario":scenario_name,"method":method_name,"seed":seed,
                                     "state":summary.get("termination","unknown"),"run_dir":str(run_dir)})
                else:
                    rows.append({
                        "scenario": scenario_name, "method": method_name,
                        "random_seed": seed, "seed_index": seed_index,
                        "process_return_code": completed.returncode,
                        "termination": "missing_summary",
                    })
                    manifest.append({"scenario":scenario_name,"method":method_name,"seed":seed,
                                     "state":"missing_summary","run_dir":str(run_dir)})
                if completed.returncode and not args.keep_going:
                    raise SystemExit(f"run failed: {scenario_name}/{method_name}/seed={seed}")

    if args.dry_run:
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DRY RUN] {command_count} commands")
        return

    fields = sorted({key for row in rows for key in row})
    csv_path = root / "benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Saved matrix] {csv_path.resolve()}")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
