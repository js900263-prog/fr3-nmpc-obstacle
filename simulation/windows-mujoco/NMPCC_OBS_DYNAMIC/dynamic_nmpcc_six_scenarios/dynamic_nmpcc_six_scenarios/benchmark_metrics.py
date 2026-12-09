"""논문용 실행 로그에서 안전·작업·협력·부드러움 지표를 계산한다."""
from __future__ import annotations

import numpy as np


def _rms(values) -> float:
    """임의 shape 배열의 전체 원소에 대한 RMS를 계산한다."""
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(np.square(array)))) if array.size else float("nan")


def _path_length(points) -> float:
    """연속한 3차원 점 사이 거리의 합으로 실제 이동 경로 길이를 계산한다."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _safe_array(arrays: dict, name: str, dtype=float):
    """Return an optional field without breaking compatibility with older NPZ logs."""
    return np.asarray(arrays.get(name, []), dtype=dtype)


def _detour(path_length: float, start, target) -> float:
    straight = float(np.linalg.norm(np.asarray(target) - np.asarray(start)))
    return float(path_length / straight - 1.0) if straight > 1.0e-9 else float("nan")


def _completion_time(times, target_error, threshold=0.02, dwell_s=0.5):
    """양팔 목표오차가 threshold 이하로 dwell_s 동안 유지된 최초 시각을 찾는다."""
    times = np.asarray(times, dtype=float)
    errors = np.asarray(target_error, dtype=float)
    if not len(times):
        return None
    good = np.all(errors <= threshold, axis=1)
    for index in np.flatnonzero(good):
        end = int(np.searchsorted(times, times[index] + dwell_s, side="left"))
        if end < len(times) and np.all(good[index:end + 1]):
            return float(times[index])
    return None


def _deadlock_ratio(times, target_error, window_s=1.0,
                    progress_epsilon_m=0.005, goal_error_m=0.05) -> float:
    """목표가 먼데 1초간 평균 목표오차가 거의 줄지 않은 표본 비율."""
    times = np.asarray(times, dtype=float)
    error = np.mean(np.asarray(target_error, dtype=float), axis=1)
    if not len(times):
        return float("nan")
    stalled = np.zeros(len(times), dtype=bool)
    for index, now in enumerate(times):
        previous = int(np.searchsorted(times, now - window_s, side="left"))
        if now - times[previous] >= 0.9 * window_s:
            progress = error[previous] - error[index]
            stalled[index] = error[index] > goal_error_m and progress < progress_epsilon_m
    return float(stalled.mean())


def compute_run_metrics(arrays: dict, d_safe: float, ttc_critical: float,
                        completion_threshold_m: float = 0.02) -> dict:
    """run_step3 로그 배열을 JSON 직렬화 가능한 정량 지표로 변환한다."""
    times = np.asarray(arrays.get("time", []), dtype=float)
    if not len(times):
        return {}
    distances = np.asarray(arrays["distance"], dtype=float)
    diagnostics = np.asarray(arrays["diagnostics"], dtype=float)
    target_error = np.asarray(arrays["target_error"], dtype=float)
    min_per_sample = np.min(distances, axis=(1, 2))
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    metrics = {
        "min_distance_L_m": float(np.min(distances[:, 0, :])),
        "min_distance_R_m": float(np.min(distances[:, 1, :])),
        "safe_violation_ratio": float(np.mean(min_per_sample < d_safe)),
        "safe_violation_time_s": float(np.sum(min_per_sample < d_safe) * dt),
        "collision_ratio": float(np.mean(min_per_sample < 0.0)),
        "min_ttc_s": float(np.min(diagnostics[:, :, 2])),
        "critical_ttc_ratio": float(np.mean(np.min(diagnostics[:, :, 2], axis=1) < ttc_critical)),
        "target_error_rms_m": _rms(target_error),
        "final_target_error_L_m": float(target_error[-1, 0]),
        "final_target_error_R_m": float(target_error[-1, 1]),
        "path_length_L_m": _path_length(arrays["rL"]),
        "path_length_R_m": _path_length(arrays["rR"]),
        "task_completion_time_s": _completion_time(
            times, target_error, threshold=completion_threshold_m),
        "deadlock_sample_ratio": _deadlock_ratio(times, target_error),
        "fallback_ratio": float(np.mean(np.asarray(arrays.get("fallback", []), dtype=bool))),
    }
    path_l = metrics["path_length_L_m"]
    path_r = metrics["path_length_R_m"]
    if all(name in arrays for name in ("rL_init", "rR_init", "rL_ref", "rR_ref")):
        straight_l = float(np.linalg.norm(np.asarray(arrays["rL_ref"]) - np.asarray(arrays["rL_init"])))
        straight_r = float(np.linalg.norm(np.asarray(arrays["rR_ref"]) - np.asarray(arrays["rR_init"])))
        metrics.update(straight_distance_L_m=straight_l, straight_distance_R_m=straight_r,
                       detour_ratio_L=_detour(path_l, arrays["rL_init"], arrays["rL_ref"]),
                       detour_ratio_R=_detour(path_r, arrays["rR_init"], arrays["rR_ref"]))
    optional = {
        "relative_error_rms_m": "relative_error",
        "relative_velocity_rms_mps": "relative_velocity",
        "force_error_rms_N": "force_error",
        "joint_velocity_rms_radps": "qdot",
        "prediction_rmse_m": "prediction_rmse",
        "prediction_max_error_m": "prediction_max",
    }
    for output_name, input_name in optional.items():
        if input_name in arrays and np.asarray(arrays[input_name]).size:
            values = np.asarray(arrays[input_name], dtype=float)
            metrics[output_name] = (
                float(np.nanmean(values)) if input_name.startswith("prediction_") else _rms(values)
            )
    tau = np.asarray(arrays.get("tau", []), dtype=float)
    if tau.size:
        metrics["torque_rms_Nm"] = _rms(tau)
        metrics["torque_delta_rms_Nm"] = _rms(np.diff(tau, axis=0)) if len(tau) > 1 else 0.0
    prediction_velocity_error = _safe_array(arrays, "solve_velocity_error_by_stage")
    if prediction_velocity_error.size:
        metrics["prediction_velocity_rmse_mps"] = _rms(prediction_velocity_error)
        metrics["prediction_velocity_max_error_mps"] = float(np.nanmax(prediction_velocity_error))
    signed = _safe_array(arrays, "pass_signed_coordinate")
    if signed.size:
        valid = np.isfinite(signed)
        metrics["front_side_exposure_ratio"] = float(np.mean(signed[valid] > 0)) if np.any(valid) else None
        metrics["behind_side_passage_ratio"] = float(np.mean(signed[valid] < 0)) if np.any(valid) else None
        closest_index = int(np.argmin(min_per_sample))
        metrics["signed_coordinate_at_closest_approach_m"] = float(np.nanmean(signed[closest_index]))
        metrics["pass_behind_success"] = bool(np.nanmean(signed[closest_index]) < 0)
    min_sat = _safe_array(arrays, "d_pref_min_saturated", bool)
    max_sat = _safe_array(arrays, "d_pref_max_saturated", bool)
    if min_sat.size:
        metrics["d_pref_min_saturation_ratio"] = float(np.mean(min_sat))
    if max_sat.size:
        metrics["d_pref_max_saturation_ratio"] = float(np.mean(max_sat))
    solve_times = _safe_array(arrays, "solve_solve_time")
    if solve_times.size:
        metrics["solve_time_p90_s"] = float(np.nanquantile(solve_times, .90))
        metrics["solve_time_p99_s"] = float(np.nanquantile(solve_times, .99))
    iterations = _safe_array(arrays, "solve_iterations")
    if iterations.size and np.any(np.isfinite(iterations)):
        metrics["ipopt_iterations_mean"] = float(np.nanmean(iterations))
        metrics["ipopt_iterations_max"] = float(np.nanmax(iterations))
    violation = _safe_array(arrays, "solve_constraint_violation")
    if violation.size and np.any(np.isfinite(violation)):
        metrics["constraint_violation_max"] = float(np.nanmax(violation))
    shares = _safe_array(arrays, "solve_cost_shares")
    if shares.size:
        metrics["cost_share_abs_sum_mean"] = float(np.nanmean(np.nansum(np.abs(shares), axis=1)))

    # Compact automatic interpretation; it describes measured trade-offs, not causality.
    detours = [metrics.get("detour_ratio_L"), metrics.get("detour_ratio_R")]
    finite_detours = [value for value in detours if value is not None and np.isfinite(value)]
    mean_detour = float(np.mean(finite_detours)) if finite_detours else float("nan")
    if metrics["safe_violation_ratio"] == 0 and np.isfinite(mean_detour) and mean_detour < .25:
        metrics["automatic_tradeoff_label"] = "safe_with_small_detour"
    elif metrics["safe_violation_ratio"] == 0 and np.isfinite(mean_detour):
        metrics["automatic_tradeoff_label"] = "safe_but_large_detour"
    elif metrics["deadline_miss_ratio"] if "deadline_miss_ratio" in metrics else False:
        metrics["automatic_tradeoff_label"] = "deadline_limited"
    else:
        metrics["automatic_tradeoff_label"] = "safety_not_established"
    return metrics
