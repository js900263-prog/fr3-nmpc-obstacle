"""논문 비교용 6개 동적 장애물 시나리오.

실제 장애물 운동(state_at)과 MPC가 받는 예측열(predict_for_mpc)을 분리한다.
따라서 모든 방법이 동일한 실제 궤적과 동일한 random seed를 사용한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-9:
        raise ValueError("trajectory axis must be non-zero")
    return vector / norm


def _lateral_axis(axis: np.ndarray) -> np.ndarray:
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(axis, reference))) > 0.9:
        reference = np.array([1.0, 0.0, 0.0])
    return _unit(np.cross(axis, reference))


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    motion: str
    speed_mps: float
    radius_m: float
    recommended_duration_s: float
    seed: int = 20261003
    stop_start_s: float = 2.2
    stop_duration_s: float = 1.5
    random_radius_range_m: Tuple[float, float] = (0.05, 0.12)
    random_speed_range_mps: Tuple[float, float] = (0.065, 0.25)
    random_lateral_range_m: Tuple[float, float] = (-0.05, 0.05)
    random_acceleration_limit_mps2: float = 0.15
    random_acceleration_update_s: float = 0.5
    random_max_speed_mps: float = 0.30


@dataclass(frozen=True)
class EpisodeParameters:
    seed: int
    radius_m: float
    initial_speed_mps: float
    lateral_offset_m: float


@dataclass(frozen=True)
class MethodSpec:
    name: str
    description: str
    prediction_policy: str
    preference_mode: str
    risk_weights_m: Tuple[float, float, float]
    uncertainty_growth_mps: float = 0.0

    @property
    def dynamic_preference(self) -> bool:
        return self.preference_mode != "static"


@dataclass
class Prediction:
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray


SCENARIOS: Dict[str, ScenarioSpec] = {
    "S1_SMALL_SLOW": ScenarioSpec(
        "S1_SMALL_SLOW", "작은 장애물(r=0.05 m), 느린 등속 횡단(v=0.065 m/s)",
        "constant_velocity", 0.065, 0.05, 12.0),
    "S2_SMALL_FAST": ScenarioSpec(
        "S2_SMALL_FAST", "작은 장애물(r=0.05 m), 빠른 등속 횡단(v=0.145 m/s)",
        "constant_velocity", 0.145, 0.05, 8.0),
    "S3_LARGE_SLOW": ScenarioSpec(
        "S3_LARGE_SLOW", "큰 장애물(r=0.12 m), 느린 등속 횡단(v=0.065 m/s)",
        "constant_velocity", 0.065, 0.12, 12.0),
    "S4_LARGE_FAST": ScenarioSpec(
        "S4_LARGE_FAST", "큰 장애물(r=0.12 m), 빠른 등속 횡단(v=0.145 m/s)",
        "constant_velocity", 0.145, 0.12, 8.0),
    "S5_STOP_AND_GO": ScenarioSpec(
        "S5_STOP_AND_GO", "중간에서 1.5 s 정지한 뒤 재출발(r=0.08 m, v=0.16 m/s)",
        "stop_and_go", 0.16, 0.08, 9.0, stop_start_s=2.2, stop_duration_s=1.5),
    "S6_RANDOM_MONTE_CARLO": ScenarioSpec(
        "S6_RANDOM_MONTE_CARLO",
        "seed별 반경·초기속도·횡오프셋·0.5 s 구간 가속도를 표본화",
        "random_acceleration", 0.10, 0.08, 10.0),
}


METHODS: Dict[str, MethodSpec] = {
    "M1_CURRENT_SNAPSHOT": MethodSpec(
        "M1_CURRENT_SNAPSHOT", "현재 위치만 받고 horizon에서 장애물 정지 가정",
        "current_hold", "static", (0.015, 0.025, 0.040)),
    "M2_CV_STATIC_PREF": MethodSpec(
        "M2_CV_STATIC_PREF", "등속 미래 위치열 + 정적 Dpref",
        "constant_velocity", "static", (0.015, 0.025, 0.040)),
    "M3_V3_FULL_HELD": MethodSpec(
        "M3_V3_FULL_HELD", "V3: 등속 미래열 + 현재 Rd/Rv/TTC Dpref를 solve 동안 고정",
        "constant_velocity", "held_current", (0.015, 0.025, 0.040)),
    "M4_NO_RV_ABLATION": MethodSpec(
        "M4_NO_RV_ABLATION", "등속 미래열 + 현재 Rd/TTC Dpref 고정(Rv 제거)",
        "constant_velocity", "held_current", (0.015, 0.0, 0.040)),
    "M5_HORIZON_RISK": MethodSpec(
        "M5_HORIZON_RISK", "등속 미래열의 각 k에서 Rd/TTC와 Dpref 재계산",
        "constant_velocity", "horizon", (0.015, 0.0, 0.040)),
}


class BenchmarkObstacle:
    """두 nominal arm path를 차례로 횡단하는 구형 장애물.

    random 시나리오는 생성 시 모든 knot를 미리 적분한다. 제어 루프의
    state_at()은 배열 인덱싱 한 번으로 끝나므로 solver timing을 오염시키지 않는다.
    """

    def __init__(self, spec: ScenarioSpec, cross_left, cross_right,
                 extra_m: float = 0.12, simulation_duration_s: float | None = None,
                 prediction_padding_s: float = 1.0):
        self.spec = spec
        self.cross_left = np.asarray(cross_left, dtype=float).reshape(3)
        self.cross_right = np.asarray(cross_right, dtype=float).reshape(3)
        self.axis = _unit(self.cross_right - self.cross_left)
        self.lateral_axis = _lateral_axis(self.axis)
        center = 0.5 * (self.cross_left + self.cross_right)
        half_span = 0.5 * float(np.linalg.norm(self.cross_right - self.cross_left)) + float(extra_m)
        self.path_length = 2.0 * half_span

        rng = np.random.default_rng(spec.seed)
        if spec.motion == "random_acceleration":
            radius = rng.uniform(*spec.random_radius_range_m)
            speed = rng.uniform(*spec.random_speed_range_mps)
            lateral = rng.uniform(*spec.random_lateral_range_m)
        else:
            radius, speed, lateral = spec.radius_m, spec.speed_mps, 0.0
        self.episode = EpisodeParameters(spec.seed, float(radius), float(speed), float(lateral))
        self.center = center + self.episode.lateral_offset_m * self.lateral_axis
        self.start = self.center - half_span * self.axis
        self.end = self.center + half_span * self.axis

        self._random_dt = float(spec.random_acceleration_update_s)
        self._knot_positions = None
        self._knot_velocities = None
        self._knot_accelerations = None
        if spec.motion == "random_acceleration":
            duration = (spec.recommended_duration_s if simulation_duration_s is None
                        else float(simulation_duration_s)) + float(prediction_padding_s)
            self._precompute_random_knots(rng, duration)

    @property
    def radius_m(self) -> float:
        return self.episode.radius_m

    @property
    def initial_speed_mps(self) -> float:
        return self.episode.initial_speed_mps

    @property
    def lateral_offset_m(self) -> float:
        return self.episode.lateral_offset_m

    def _clamp_path(self, position: np.ndarray, velocity: np.ndarray):
        progress = float(np.dot(position - self.start, self.axis))
        if progress <= 0.0:
            return self.start.copy(), (np.zeros(3) if np.dot(velocity, self.axis) < 0 else velocity)
        if progress >= self.path_length:
            return self.end.copy(), np.zeros(3)
        return position, velocity

    def _precompute_random_knots(self, rng: np.random.Generator, duration_s: float) -> None:
        count = int(np.ceil(max(0.0, duration_s) / self._random_dt)) + 2
        limit = self.spec.random_acceleration_limit_mps2
        accelerations = rng.uniform(-limit, limit, size=count)[:, None] * self.axis
        positions = np.empty((count + 1, 3), dtype=float)
        velocities = np.empty((count + 1, 3), dtype=float)
        positions[0] = self.start
        velocities[0] = self.initial_speed_mps * self.axis
        for index in range(count):
            dt = self._random_dt
            acceleration = accelerations[index]
            next_velocity = velocities[index] + acceleration * dt
            along_speed = float(np.clip(np.dot(next_velocity, self.axis),
                                        0.0, self.spec.random_max_speed_mps))
            next_velocity = along_speed * self.axis
            positions[index + 1] = positions[index] + 0.5 * (velocities[index] + next_velocity) * dt
            velocities[index + 1] = next_velocity
            positions[index + 1], velocities[index + 1] = self._clamp_path(
                positions[index + 1], velocities[index + 1])
        self._knot_positions = positions
        self._knot_velocities = velocities
        self._knot_accelerations = accelerations

    def _random_state_at(self, time_s: float):
        index = min(int(time_s // self._random_dt), len(self._knot_accelerations) - 1)
        local_t = float(np.clip(time_s - index * self._random_dt, 0.0, self._random_dt))
        position = self._knot_positions[index].copy()
        velocity0 = self._knot_velocities[index].copy()
        acceleration = self._knot_accelerations[index]
        velocity = velocity0 + acceleration * local_t
        along_speed = float(np.clip(np.dot(velocity, self.axis),
                                    0.0, self.spec.random_max_speed_mps))
        velocity = along_speed * self.axis
        position += 0.5 * (velocity0 + velocity) * local_t
        return self._clamp_path(position, velocity)

    def state_at(self, time_s: float):
        t = max(0.0, float(time_s))
        if self.spec.motion == "constant_velocity":
            velocity = self.initial_speed_mps * self.axis
            return self._clamp_path(self.start + velocity * t, velocity)
        if self.spec.motion == "stop_and_go":
            s = self.spec
            if t < s.stop_start_s:
                moving_time, speed = t, self.initial_speed_mps
            elif t < s.stop_start_s + s.stop_duration_s:
                moving_time, speed = s.stop_start_s, 0.0
            else:
                moving_time, speed = t - s.stop_duration_s, self.initial_speed_mps
            return self._clamp_path(self.start + self.initial_speed_mps * moving_time * self.axis,
                                    speed * self.axis)
        if self.spec.motion == "random_acceleration":
            return self._random_state_at(t)
        raise ValueError(f"unsupported motion: {self.spec.motion}")

    def true_prediction(self, current_time_s: float, dt: float, horizon: int) -> Prediction:
        times = float(current_time_s) + float(dt) * np.arange(int(horizon) + 1)
        states = [self.state_at(t) for t in times]
        return Prediction(times, np.stack([state[0] for state in states]),
                          np.stack([state[1] for state in states]))

    def predict_for_mpc(self, method: MethodSpec, current_time_s: float,
                        dt: float, horizon: int) -> Prediction:
        times = float(current_time_s) + float(dt) * np.arange(int(horizon) + 1)
        p_now, v_now = self.state_at(current_time_s)
        if method.prediction_policy == "current_hold":
            positions = np.repeat(p_now[None, :], len(times), axis=0)
            velocities = np.zeros_like(positions)
        elif method.prediction_policy == "constant_velocity":
            tau = (times - float(current_time_s))[:, None]
            positions = p_now[None, :] + tau * v_now[None, :]
            velocities = np.repeat(v_now[None, :], len(times), axis=0)
        else:
            raise ValueError(f"unsupported prediction policy: {method.prediction_policy}")
        return Prediction(times, positions, velocities)

    def episode_metadata(self) -> dict:
        return {
            "seed": self.episode.seed,
            "radius_m": self.radius_m,
            "initial_speed_mps": self.initial_speed_mps,
            "lateral_offset_m": self.lateral_offset_m,
            "acceleration_limit_mps2": (self.spec.random_acceleration_limit_mps2
                                         if self.spec.motion == "random_acceleration" else 0.0),
        }


def get_scenario(name: str) -> ScenarioSpec:
    try:
        return SCENARIOS[name]
    except KeyError as exc:
        raise ValueError(f"unknown scenario {name}; choose from {sorted(SCENARIOS)}") from exc


def get_method(name: str) -> MethodSpec:
    try:
        return METHODS[name]
    except KeyError as exc:
        raise ValueError(f"unknown method {name}; choose from {sorted(METHODS)}") from exc
