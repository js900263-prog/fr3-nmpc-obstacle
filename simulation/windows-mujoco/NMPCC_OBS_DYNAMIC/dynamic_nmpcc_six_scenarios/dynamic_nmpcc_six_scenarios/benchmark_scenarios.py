"""논문 비교용 6개 동적 장애물 시나리오.

실제 장애물 운동(state_at)과 MPC가 받는 예측열(predict_for_mpc)을 분리한다.
따라서 모든 방법이 동일한 실제 궤적과 동일한 random seed를 사용한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from config import METHOD_CONFIG, SCENARIO_CONFIG


def _unit(vector: np.ndarray) -> np.ndarray:
    """3차원 벡터를 단위벡터로 변환하고 영벡터 입력을 거부한다."""
    vector = np.asarray(vector, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-9:
        raise ValueError("trajectory axis must be non-zero")
    return vector / norm


def _lateral_axis(axis: np.ndarray) -> np.ndarray:
    """진행축과 직교하는 횡방향 단위벡터를 안정적으로 만든다."""
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(axis, reference))) > 0.9:
        reference = np.array([1.0, 0.0, 0.0])
    return _unit(np.cross(axis, reference))


@dataclass(frozen=True)
class ScenarioSpec:
    """장애물 한 시나리오의 운동 종류, 크기, 속도 및 난수 범위."""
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
    """한 episode가 시작될 때 seed로 확정된 실제 장애물 파라미터."""
    seed: int
    radius_m: float
    initial_speed_mps: float
    lateral_offset_m: float


@dataclass(frozen=True)
class MethodSpec:
    """비교 제어법별 장애물 예측정책과 선호거리 계산정책."""
    name: str
    description: str
    prediction_policy: str
    preference_mode: str
    risk_weights_m: Tuple[float, float, float]
    uncertainty_growth_mps: float = 0.0

    @property
    def dynamic_preference(self) -> bool:
        """정적 선호거리 외의 정책이면 True를 반환한다."""
        return self.preference_mode != "static"


@dataclass
class Prediction:
    """N+1개 시각의 장애물 위치 및 속도 예측열."""
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray


def _build_scenarios() -> Dict[str, ScenarioSpec]:
    """config.py의 사용자 설정을 불변 ScenarioSpec 객체로 변환한다."""
    scenarios: Dict[str, ScenarioSpec] = {}
    for name, values in SCENARIO_CONFIG.items():
        options = dict(values)
        duration = options.pop("duration_s")
        scenarios[name] = ScenarioSpec(
            name=name,
            recommended_duration_s=duration,
            **options,
        )
    return scenarios


def _build_methods() -> Dict[str, MethodSpec]:
    """config.py의 M1~M5 설정을 MethodSpec 객체로 변환한다."""
    return {
        name: MethodSpec(name=name, **dict(values))
        for name, values in METHOD_CONFIG.items()
    }


SCENARIOS: Dict[str, ScenarioSpec] = _build_scenarios()
METHODS: Dict[str, MethodSpec] = _build_methods()


class BenchmarkObstacle:
    """두 nominal arm path를 차례로 횡단하는 구형 장애물.

    random 시나리오는 생성 시 모든 knot를 미리 적분한다. 제어 루프의
    state_at()은 배열 인덱싱 한 번으로 끝나므로 solver timing을 오염시키지 않는다.
    """

    def __init__(self, spec: ScenarioSpec, cross_left, cross_right,
                 extra_m: float = 0.12, simulation_duration_s: float | None = None,
                 prediction_padding_s: float = 1.0):
        """두 nominal arm path의 교차점으로 장애물 횡단 경로를 구성한다."""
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
        """현재 episode에서 사용되는 실제 장애물 구 반지름."""
        return self.episode.radius_m

    @property
    def initial_speed_mps(self) -> float:
        """현재 episode에서 사용되는 초기 진행속도."""
        return self.episode.initial_speed_mps

    @property
    def lateral_offset_m(self) -> float:
        """기본 횡단경로에 더한 seed 기반 측면 오프셋."""
        return self.episode.lateral_offset_m

    def _clamp_path(self, position: np.ndarray, velocity: np.ndarray):
        """장애물이 유한한 start-end 선분 밖으로 이탈하지 않도록 제한한다."""
        progress = float(np.dot(position - self.start, self.axis))
        if progress <= 0.0:
            return self.start.copy(), (np.zeros(3) if np.dot(velocity, self.axis) < 0 else velocity)
        if progress >= self.path_length:
            return self.end.copy(), np.zeros(3)
        return position, velocity

    def _precompute_random_knots(self, rng: np.random.Generator, duration_s: float) -> None:
        """제어시간 측정을 오염시키지 않도록 랜덤 가속도 궤적을 미리 적분한다."""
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
        """미리 계산한 knot 내부를 등가속도로 보간해 연속 상태를 반환한다."""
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
        """시나리오 운동법칙에 따른 실제 장애물 위치와 속도를 반환한다."""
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
        """성능평가용 실제 미래 궤적을 N+1개 표본으로 반환한다."""
        times = float(current_time_s) + float(dt) * np.arange(int(horizon) + 1)
        states = [self.state_at(t) for t in times]
        return Prediction(times, np.stack([state[0] for state in states]),
                          np.stack([state[1] for state in states]))

    def predict_for_mpc(self, method: MethodSpec, current_time_s: float,
                        dt: float, horizon: int) -> Prediction:
        """선택한 비교방법이 MPC에 제공받는 장애물 예측열을 생성한다."""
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
        """결과 재현에 필요한 seed와 표본화 파라미터를 직렬화한다."""
        return {
            "seed": self.episode.seed,
            "radius_m": self.radius_m,
            "initial_speed_mps": self.initial_speed_mps,
            "lateral_offset_m": self.lateral_offset_m,
            "acceleration_limit_mps2": (self.spec.random_acceleration_limit_mps2
                                         if self.spec.motion == "random_acceleration" else 0.0),
        }


def get_scenario(name: str) -> ScenarioSpec:
    """이름으로 시나리오를 조회하고 유효한 선택지를 포함해 오류를 알린다."""
    try:
        return SCENARIOS[name]
    except KeyError as exc:
        raise ValueError(f"unknown scenario {name}; choose from {sorted(SCENARIOS)}") from exc


def get_method(name: str) -> MethodSpec:
    """이름으로 제어 비교방법을 조회한다."""
    try:
        return METHODS[name]
    except KeyError as exc:
        raise ValueError(f"unknown method {name}; choose from {sorted(METHODS)}") from exc
