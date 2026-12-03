"""논문 핵심 동적 장애물 실험을 짧은 preset으로 실행한다."""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
CORE = HERE / "core"
RUNNER = CORE / "run_step3.py"

PRESETS = {
    # 세 종류의 난이도만 빠르게 눈으로 확인한다.
    "quick": [
        ("S4_LARGE_FAST", "M4_NO_RV_ABLATION", 4.0, 20261003),
        ("S5_STOP_AND_GO", "M4_NO_RV_ABLATION", 4.5, 20261003),
        ("S6_RANDOM_MONTE_CARLO", "M4_NO_RV_ABLATION", 5.0, 20261003),
    ],
    # 정적 선호거리와 제안 동적 선호거리를 같은 조건에서 비교한다.
    "focused": [
        (scenario, method, seconds, 20261003)
        for scenario, seconds in (
            ("S4_LARGE_FAST", 8.0),
            ("S5_STOP_AND_GO", 9.0),
            ("S6_RANDOM_MONTE_CARLO", 10.0),
        )
        for method in ("M2_CV_STATIC_PREF", "M4_NO_RV_ABLATION")
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("single", *PRESETS), default="quick")
    parser.add_argument("--scenario", default="S5_STOP_AND_GO")
    parser.add_argument("--method", default="M4_NO_RV_ABLATION")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--xml", default=None, help="생략하면 기존 프로젝트 XML 자동 탐색")
    parser.add_argument("--output", default=None)
    parser.add_argument("--viewer", action="store_true", help="MuJoCo 창을 열어 동작 확인")
    parser.add_argument("--core-plots", action="store_true", help="기존 plots.py 그림도 함께 생성")
    parser.add_argument("--geometry", choices=("surface", "center"), default="surface")
    parser.add_argument("--keep-going", action="store_true", help="한 run 실패 후에도 다음 run 실행")
    return parser.parse_args()


def run_matrix(args):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(args.output) if args.output else HERE / "results" / f"{args.preset}_{stamp}"
    root.mkdir(parents=True, exist_ok=True)
    if args.preset == "single":
        jobs = [(args.scenario, args.method, args.seconds or 5.0, args.seed)]
    else:
        jobs = PRESETS[args.preset]

    failures = []
    for scenario, method, seconds, seed in jobs:
        run_dir = root / scenario / f"seed_{seed}" / method
        command = [
            sys.executable, str(RUNNER),
            "--scenario", scenario,
            "--method", method,
            "--geometry", args.geometry,
            "--seconds", str(seconds),
            "--seed", str(seed),
            "--output", str(run_dir),
        ]
        if args.xml:
            command += ["--xml", args.xml]
        if not args.viewer:
            command.append("--headless")
        if not args.core_plots:
            command.append("--no-plots")
        print("\n[RUN]", " ".join(command), flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            failures.append((scenario, method, seed, completed.returncode))
            if not args.keep_going:
                break

    analyzer = HERE / "analyze_focus_results.py"
    subprocess.run([sys.executable, str(analyzer), str(root)], check=False)
    print(f"\n[RESULT ROOT] {root.resolve()}")
    if failures:
        print("[PROCESS FAILURES]", failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_matrix(parse_args()))
