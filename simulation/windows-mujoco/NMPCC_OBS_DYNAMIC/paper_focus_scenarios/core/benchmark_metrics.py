"""논문용 실행 로그에서 안전·작업·협력·부드러움 지표를 계산한다."""
from __future__ import annotations

import numpy as np


def _rms(values) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(np.square(array)))) if array.size else float("nan")


def _path_length(points) -> float:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _completion_time(times, target_error, threshold=0.02, dwell_s=0.5):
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
    return metrics
