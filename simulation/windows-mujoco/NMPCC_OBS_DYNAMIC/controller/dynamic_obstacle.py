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


@dataclass(frozen=True)
class DynamicRiskParameters:
    """거리·접근속도·TTC 위험도 파라미터."""

    d_safe: float = 0.070
    d_influence: float = 0.240

    v_close_reference: float = 0.50

    ttc_min: float = 0.30
    ttc_critical: float = 2.00

    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if not self.d_influence > self.d_safe:
            raise ValueError("d_influence must be greater than d_safe")

        if self.v_close_reference <= 0.0:
            raise ValueError("v_close_reference must be positive")

        if not self.ttc_critical > self.ttc_min:
            raise ValueError("ttc_critical must be greater than ttc_min")


@dataclass(frozen=True)
class DynamicRisk:
    """정규화된 동적 위험도 결과."""

    clearance: float
    closing_speed: float
    ttc: float

    distance_risk: float
    velocity_risk: float
    ttc_risk: float


def surface_clearance(
    robot_position,
    obstacle_position,
    robot_radius: float = 0.0,
    obstacle_radius: float = 0.0,
) -> float:
    """
    로봇 대표점/구와 장애물 구의 표면 간 거리.

    clearance = center_distance - robot_radius - obstacle_radius

    음수이면 이미 두 형상이 겹친 상태이다.
    """
    robot_position = _vec3(robot_position, "robot_position")
    obstacle_position = _vec3(obstacle_position, "obstacle_position")

    center_distance = np.linalg.norm(obstacle_position - robot_position)

    return float(
        center_distance
        - float(robot_radius)
        - float(obstacle_radius)
    )


def calculate_closing_speed(
    robot_position,
    robot_velocity,
    obstacle_position,
    obstacle_velocity,
    epsilon: float = 1.0e-8,
) -> float:
    """
    로봇과 장애물이 서로 접근하는 속도만 계산한다.

    relative_position = p_obs - p_robot
    relative_velocity = v_obs - v_robot

    distance_rate > 0 : 멀어지는 중
    distance_rate < 0 : 가까워지는 중

    closing_speed = max(0, -distance_rate)
    """
    robot_position = _vec3(robot_position, "robot_position")
    robot_velocity = _vec3(robot_velocity, "robot_velocity")
    obstacle_position = _vec3(obstacle_position, "obstacle_position")
    obstacle_velocity = _vec3(obstacle_velocity, "obstacle_velocity")

    relative_position = obstacle_position - robot_position
    center_distance = float(np.linalg.norm(relative_position))

    if center_distance <= epsilon:
        return 0.0

    direction = relative_position / center_distance
    relative_velocity = obstacle_velocity - robot_velocity
    distance_rate = float(np.dot(direction, relative_velocity))

    return max(0.0, -distance_rate)


def calculate_ttc(
    clearance: float,
    d_safe: float,
    closing_speed: float,
    epsilon: float = 1.0e-8,
) -> float:
    """
    안전거리 경계까지 남은 TTC를 계산한다.

    TTC = max(clearance - d_safe, 0) / closing_speed

    접근하지 않으면 TTC = infinity.
    """
    clearance = float(clearance)
    d_safe = float(d_safe)
    closing_speed = float(closing_speed)

    if closing_speed <= epsilon:
        return float("inf")

    remaining_gap = max(clearance - d_safe, 0.0)

    return float(remaining_gap / (closing_speed + epsilon))


def calculate_dynamic_risk(
    robot_position,
    robot_velocity,
    obstacle_position,
    obstacle_velocity,
    parameters: DynamicRiskParameters,
    robot_radius: float = 0.0,
    obstacle_radius: float = 0.0,
) -> DynamicRisk:
    """거리, 접근속도, TTC 위험도를 모두 계산한다."""
    clearance = surface_clearance(
        robot_position=robot_position,
        obstacle_position=obstacle_position,
        robot_radius=robot_radius,
        obstacle_radius=obstacle_radius,
    )

    closing_speed = calculate_closing_speed(
        robot_position=robot_position,
        robot_velocity=robot_velocity,
        obstacle_position=obstacle_position,
        obstacle_velocity=obstacle_velocity,
        epsilon=parameters.epsilon,
    )

    ttc = calculate_ttc(
        clearance=clearance,
        d_safe=parameters.d_safe,
        closing_speed=closing_speed,
        epsilon=parameters.epsilon,
    )

    distance_risk = clip01(
        (parameters.d_influence - clearance)
        / (parameters.d_influence - parameters.d_safe)
    )

    velocity_risk = clip01(
        closing_speed / parameters.v_close_reference
    )

    if np.isfinite(ttc):
        ttc_risk = clip01(
            (parameters.ttc_critical - ttc)
            / (parameters.ttc_critical - parameters.ttc_min)
        )
    else:
        ttc_risk = 0.0

    return DynamicRisk(
        clearance=clearance,
        closing_speed=closing_speed,
        ttc=ttc,
        distance_risk=distance_risk,
        velocity_risk=velocity_risk,
        ttc_risk=ttc_risk,
    )


@dataclass(frozen=True)
class AdaptivePreferenceParameters:
    """
    정적 의미론적 위험도와 동적 위험도를 결합하는 초기 파라미터.

    동적 gain은 우선 디버깅용 초기값이며,
    최종 논문값은 ablation 실험 후 확정한다.
    """

    d_safe: float = 0.070
    d_pref_min: float = 0.105
    d_pref_max: float = 0.240

    m0: float = 0.035
    m_rho: float = 0.145
    m_force: float = 0.030

    m_distance: float = 0.015
    m_velocity: float = 0.025
    m_ttc: float = 0.040

    w0: float = 0.55
    w_rho: float = 0.55
    w_cooperation_relief: float = 0.20

    w_distance: float = 0.10
    w_velocity: float = 0.20
    w_ttc: float = 0.35

    w_min: float = 0.20
    w_max: float = 1.60


@dataclass(frozen=True)
class AdaptivePreference:
    d_static: float
    w_static: float

    d_preferred: float
    w_preferred: float


def calculate_adaptive_preference(
    rho_obstacle: float,
    eta_cooperation: float,
    eta_force: float,
    risk: DynamicRisk,
    parameters: AdaptivePreferenceParameters,
) -> AdaptivePreference:
    """
    기존 정적 식과 동적 위험도를 결합한다.

    D_static =
        D_safe + m0 + m_rho*rho + m_force*eta_f*rho

    D_preferred =
        D_static
        + m_distance*R_d
        + m_velocity*R_v
        + m_ttc*R_ttc

    w_static =
        w0 + w_rho*rho
        - w_cooperation_relief*(1-rho)*eta_cop

    w_preferred =
        w_static
        + w_distance*R_d
        + w_velocity*R_v
        + w_ttc*R_ttc
    """
    rho_obstacle = clip01(rho_obstacle)
    eta_cooperation = clip01(eta_cooperation)
    eta_force = clip01(eta_force)

    d_static_raw = (
        parameters.d_safe
        + parameters.m0
        + parameters.m_rho * rho_obstacle
        + parameters.m_force * eta_force * rho_obstacle
    )

    d_static = float(
        np.clip(
            d_static_raw,
            parameters.d_pref_min,
            parameters.d_pref_max,
        )
    )

    w_static_raw = (
        parameters.w0
        + parameters.w_rho * rho_obstacle
        - parameters.w_cooperation_relief
        * (1.0 - rho_obstacle)
        * eta_cooperation
    )

    w_static = float(
        np.clip(
            w_static_raw,
            parameters.w_min,
            parameters.w_max,
        )
    )

    d_dynamic_raw = (
        d_static
        + parameters.m_distance * risk.distance_risk
        + parameters.m_velocity * risk.velocity_risk
        + parameters.m_ttc * risk.ttc_risk
    )

    w_dynamic_raw = (
        w_static
        + parameters.w_distance * risk.distance_risk
        + parameters.w_velocity * risk.velocity_risk
        + parameters.w_ttc * risk.ttc_risk
    )

    d_preferred = float(
        np.clip(
            d_dynamic_raw,
            parameters.d_pref_min,
            parameters.d_pref_max,
        )
    )

    w_preferred = float(
        np.clip(
            w_dynamic_raw,
            parameters.w_min,
            parameters.w_max,
        )
    )

    return AdaptivePreference(
        d_static=d_static,
        w_static=w_static,
        d_preferred=d_preferred,
        w_preferred=w_preferred,
    )
