"""Causal obstacle predictors used by the controller and predictor ablations.

Only the current and earlier observations are accepted by the non-oracle models.
The oracle path is deliberately explicit and is reserved for upper-bound diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


PREDICTOR_NAMES = ("current_hold", "constant_velocity", "constant_acceleration", "oracle")


def _vec3(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def _clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit or norm == 0.0 else vector * (limit / norm)


@dataclass(frozen=True)
class PredictionResult:
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    estimated_acceleration: np.ndarray
    predictor_name: str


class ObstaclePredictor:
    """Stateful causal predictor with LPF acceleration estimation and norm limits."""

    def __init__(self, name: str, *, acceleration_lpf_alpha: float = 0.35,
                 max_acceleration_mps2: float = 0.30,
                 max_predicted_speed_mps: float = 0.50):
        if name not in PREDICTOR_NAMES:
            raise ValueError(f"unknown predictor {name}; choose from {PREDICTOR_NAMES}")
        if not 0.0 <= acceleration_lpf_alpha <= 1.0:
            raise ValueError("acceleration_lpf_alpha must be in [0, 1]")
        if max_acceleration_mps2 <= 0 or max_predicted_speed_mps <= 0:
            raise ValueError("predictor limits must be positive")
        self.name = name
        self.alpha = float(acceleration_lpf_alpha)
        self.max_acceleration = float(max_acceleration_mps2)
        self.max_speed = float(max_predicted_speed_mps)
        self.reset()

    def reset(self) -> None:
        self._previous_time = None
        self._previous_velocity = None
        self._filtered_acceleration = np.zeros(3)

    def settings(self) -> dict:
        return {
            "name": self.name,
            "acceleration_lpf_alpha": self.alpha,
            "max_acceleration_mps2": self.max_acceleration,
            "max_predicted_speed_mps": self.max_speed,
            "causal": self.name != "oracle",
            "oracle_upper_bound": self.name == "oracle",
        }

    def predict(self, position, velocity, current_time_s: float, dt: float, horizon: int,
                *, oracle_times=None, oracle_positions=None, oracle_velocities=None) -> PredictionResult:
        position = _vec3(position, "position")
        velocity = _vec3(velocity, "velocity")
        current_time_s = float(current_time_s)
        dt = float(dt)
        horizon = int(horizon)
        if not np.isfinite(current_time_s) or dt <= 0 or not np.isfinite(dt) or horizon < 1:
            raise ValueError("time must be finite, dt positive, and horizon at least 1")

        acceleration = np.zeros(3)
        if self._previous_time is not None:
            observation_dt = current_time_s - self._previous_time
            if observation_dt > 1.0e-9:
                raw = (velocity - self._previous_velocity) / observation_dt
                raw = _clip_norm(raw, self.max_acceleration)
                acceleration = ((1.0 - self.alpha) * self._filtered_acceleration
                                + self.alpha * raw)
                acceleration = _clip_norm(acceleration, self.max_acceleration)
        self._previous_time = current_time_s
        self._previous_velocity = velocity.copy()
        self._filtered_acceleration = acceleration.copy()

        times = current_time_s + dt * np.arange(horizon + 1)
        tau = (times - current_time_s)[:, None]
        if self.name == "oracle":
            if oracle_times is None or oracle_positions is None or oracle_velocities is None:
                raise ValueError("oracle requires explicit ground-truth horizon arrays")
            times = np.asarray(oracle_times, dtype=float)
            positions = np.asarray(oracle_positions, dtype=float)
            velocities = np.asarray(oracle_velocities, dtype=float)
            expected = (horizon + 1, 3)
            if times.shape != (horizon + 1,) or positions.shape != expected or velocities.shape != expected:
                raise ValueError("oracle horizon arrays have invalid shape")
        elif self.name == "current_hold":
            positions = np.repeat(position[None, :], horizon + 1, axis=0)
            velocities = np.zeros_like(positions)
            acceleration = np.zeros(3)
        elif self.name == "constant_velocity":
            positions = position[None, :] + tau * velocity[None, :]
            velocities = np.repeat(velocity[None, :], horizon + 1, axis=0)
            acceleration = np.zeros(3)
        else:
            velocities = velocity[None, :] + tau * acceleration[None, :]
            velocities = np.stack([_clip_norm(row, self.max_speed) for row in velocities])
            # Trapezoidal integration remains consistent when speed clipping is active.
            positions = np.empty_like(velocities)
            positions[0] = position
            for index in range(horizon):
                positions[index + 1] = positions[index] + 0.5 * (
                    velocities[index] + velocities[index + 1]) * dt

        if not (np.all(np.isfinite(times)) and np.all(np.isfinite(positions))
                and np.all(np.isfinite(velocities))):
            raise ValueError("prediction contains NaN or Inf")
        return PredictionResult(times, positions, velocities, acceleration.copy(), self.name)


def predictor_for_method(method_prediction_policy: str, explicit_name: str = "auto", **settings):
    """Preserve the paper definition unless an ablation explicitly overrides it."""
    name = method_prediction_policy if explicit_name == "auto" else explicit_name
    return ObstaclePredictor(name, **settings)
