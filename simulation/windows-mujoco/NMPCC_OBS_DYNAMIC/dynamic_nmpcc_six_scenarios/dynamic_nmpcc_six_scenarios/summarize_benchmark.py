"""benchmark_summary.csv를 논문 표용 평균/표준편차 CSV로 집계한다."""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


DEFAULT_METRICS = (
    "min_distance_L_m", "min_distance_R_m", "safe_violation_ratio", "collision_ratio",
    "min_ttc_s", "target_error_rms_m", "task_completion_time_s",
    "torque_delta_rms_Nm", "prediction_rmse_m",
    "solve_time_p50_s", "solve_time_p95_s", "deadline_miss_ratio",
    "solver_success_rate", "fallback_ratio",
)


def finite_number(value):
    """CSV 집계에 사용할 수 있는 유한 실수로 변환하고 실패 시 None을 반환한다."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def main():
    """여러 실행 summary를 시나리오/방법별 평균과 표준편차로 집계한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    source = Path(args.csv_path)
    destination = (Path(args.output) if args.output
                   else source.with_name("benchmark_aggregate.csv"))

    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("scenario"), row.get("method"))].append(row)

    output_rows = []
    for (scenario, method), group in sorted(groups.items()):
        result = {"scenario": scenario, "method": method, "run_count": len(group)}
        for metric in DEFAULT_METRICS:
            values = [number for row in group
                      if (number := finite_number(row.get(metric))) is not None]
            result[f"{metric}_mean"] = statistics.fmean(values) if values else ""
            result[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0 if values else ""
        output_rows.append(result)

    fields = list(output_rows[0]) if output_rows else ["scenario", "method", "run_count"]
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(destination.resolve())


if __name__ == "__main__":
    main()
