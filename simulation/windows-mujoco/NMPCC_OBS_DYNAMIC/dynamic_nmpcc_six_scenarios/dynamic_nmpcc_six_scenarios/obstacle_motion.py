from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


MotionMode = Literal["constant_velocity", "sinusoidal"]


def _vec3(value, name: str) -> np.ndarray:
    """입력값을 shape=(3,)인 실수 벡터로 변환한다."""
    array = np.asarray(value, dtype=float).reshape(-1)

    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")

    return array


def clip01(value: float) -> float:
    """값을 0~1 범위로 제한한다."""
    return float(np.clip(value, 0.0, 1.0))


@dataclass
class ObstacleState:
    """특정 시간에서의 장애물 상태."""

    position: np.ndarray
    velocity: np.ndarray


@dataclass
class ObstaclePrediction:
    """MPC horizon 동안의 장애물 예측값."""

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray


@dataclass
class DynamicObstacleModel:
    """
    동적 장애물 운동 모델.

    constant_velocity:
        p(t) = p0 + v*t

    sinusoidal:
        p(t) = p0 + A*sin(omega*t + phase)
        v(t) = A*omega*cos(omega*t + phase)
    """

    position0: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    amplitude: np.ndarray = field(default_factory=lambda: np.zeros(3))
    omega: float = 0.0
    phase: float = 0.0
    mode: MotionMode = "constant_velocity"

    def __post_init__(self) -> None:
        """벡터 shape와 운동모드/각주파수 유효성을 생성 직후 검사한다."""
        self.position0 = _vec3(self.position0, "position0")
        self.velocity = _vec3(self.velocity, "velocity")
        self.amplitude = _vec3(self.amplitude, "amplitude")
        self.omega = float(self.omega)
        self.phase = float(self.phase)

        if self.mode not in ("constant_velocity", "sinusoidal"):
            raise ValueError(f"Unsupported motion mode: {self.mode}")

        if self.omega < 0.0:
            raise ValueError("omega must be non-negative")

    def state_at(self, time_s: float) -> ObstacleState:
        """주어진 시간의 장애물 위치와 속도를 계산한다."""
        time_s = float(time_s)

        if self.mode == "constant_velocity":
            position = self.position0 + self.velocity * time_s
            velocity = self.velocity.copy()

        else:
            angle = self.omega * time_s + self.phase
            position = self.position0 + self.amplitude * np.sin(angle)
            velocity = self.amplitude * self.omega * np.cos(angle)

        return ObstacleState(
            position=np.asarray(position, dtype=float),
            velocity=np.asarray(velocity, dtype=float),
        )

    def predict(
        self,
        current_time_s: float,
        dt: float,
        horizon: int,
    ) -> ObstaclePrediction:
        """
        현재 시각부터 N단계 뒤까지 예측한다.

        반환 shape:
            times      : (N+1,)
            positions  : (N+1, 3)
            velocities : (N+1, 3)
        """
        dt = float(dt)
        horizon = int(horizon)

        if dt <= 0.0:
            raise ValueError("dt must be positive")

        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        times = current_time_s + dt * np.arange(horizon + 1)
        states = [self.state_at(time_s) for time_s in times]

        positions = np.stack([state.position for state in states], axis=0)
        velocities = np.stack([state.velocity for state in states], axis=0)

        return ObstaclePrediction(
            times=times,
            positions=positions,
            velocities=velocities,
        )


