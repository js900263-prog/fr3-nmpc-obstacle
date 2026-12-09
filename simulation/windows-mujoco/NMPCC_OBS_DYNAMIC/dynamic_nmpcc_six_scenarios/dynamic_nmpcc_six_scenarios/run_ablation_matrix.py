"""Run the requested predictor or pass-behind ablations through the resumable batch runner."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", required=True)
    parser.add_argument("--output", default="ablation_results")
    parser.add_argument("--kind", choices=("cv_ca", "pass_behind"), required=True)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    runner = Path(__file__).with_name("run_benchmark_matrix.py")
    common = [sys.executable, str(runner), "--xml", args.xml, "--preset", "paper",
              "--random-runs", "1", "--seconds-override", str(args.seconds), "--keep-going"]
    variants = (("CV", ["--predictor","constant_velocity"]),
                ("CA", ["--predictor","constant_acceleration"])) if args.kind == "cv_ca" else (
                ("OFF", ["--pass-behind","off"]), ("ON", ["--pass-behind","on"]))
    for label, options in variants:
        command = common + ["--output", str(Path(args.output) / args.kind / label)] + options
        if args.dry_run:
            command.append("--dry-run")
        print("[ABLATION]", " ".join(command), flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
