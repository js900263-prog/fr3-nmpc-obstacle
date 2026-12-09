"""동적 장애물 NMPCC의 핵심 수식만 모은 학습용/실행용 모듈.

이 파일을 읽으면 논문의 핵심 아이디어를 한곳에서 확인할 수 있다.

1. 표면 여유거리 ``d``
2. 방사방향 접근속도 ``v_close``
3. 안전선까지의 근사 TTC
4. 거리/속도/TTC 위험도 ``Rd, Rv, RTTC``
5. 위험 적응 선호거리 ``D_pref``
6. 안전선/선호거리 침범 비용
7. 장애물 진행방향 뒤쪽을 선호하는 pass-behind 비용
8. 추종/협력/힘을 혼합하는 양팔 복합 작업오차

주의
----
* 이 모듈의 수치 계수는 직접 적지 않고 모두 ``config.py``에서 가져온다.
* TTC는 현재 방사방향 상대속도가 일정하다는 국소 근사다. 정확한 충돌시각
  방정식이나 CBF 안전증명은 아니다.
* pass-behind는 hard constraint가 아니라 좌우 회피 경로 중 뒤쪽을 선호하게
  만드는 soft tie-breaker다.
"""
from functools import lru_cache

import casadi as ca
import numpy as np

from config import *


def clip_ca(value, lower, upper):
    """CasADi용 clip: ``min(upper, max(lower, value))``."""
    return ca.fmin(upper, ca.fmax(lower, value))


def _smooth_positive_ca(value, epsilon=M5_SMOOTH_EPS):
    """미분 가능한 max(value, 0) 근사. M5 최적화 비용에만 사용한다."""
    return 0.5 * (value + ca.sqrt(value * value + epsilon * epsilon))


def _smooth_max_ca(values, epsilon=M5_SMOOTH_EPS):
    """작은 벡터의 max를 연속 미분 가능한 pairwise 근사로 계산한다."""
    result = values[0]
    for index in range(1, int(values.numel())):
        other = values[index]
        result = 0.5 * (result + other + ca.sqrt((result-other)**2 + epsilon**2))
    return result


def _smooth_clip_ca(value, lower, upper, epsilon=M5_SMOOTH_EPS):
    """lower/upper kink가 없는 clip 근사."""
    return (lower + _smooth_positive_ca(value-lower, epsilon)
            - _smooth_positive_ca(value-upper, epsilon))


def _smooth_horizon_preference_ca(points, velocities, p_obs, v_obs, eta_f,
                                  combined_radii, risk_weights):
    """M5 목적함수용 smooth D_pref.

    반환 진단값은 기존 정확한 식을 유지하고, IPOPT가 미분하는 비용 경로만
    smooth max/clip으로 바꾼다. 이로써 horizon-risk의 의미를 유지하면서
    Maximum_Iterations_Exceeded를 유발하던 여러 kink를 줄인다.
    """
    risks = []
    for point, velocity, radius in zip(points, velocities, combined_radii):
        relative = p_obs - point
        center = ca.sqrt(ca.sumsqr(relative) + DISTANCE_EPS_SQ)
        direction = relative / center
        clearance = center - radius
        distance_rate = ca.dot(direction, v_obs - velocity)
        closing = _smooth_positive_ca(-distance_rate)
        rd = _smooth_clip_ca(
            (D_INFLUENCE-clearance)/(D_INFLUENCE-D_SAFE), 0.0, 1.0)
        rv = _smooth_clip_ca(closing/V_CLOSE_REFERENCE, 0.0, 1.0)
        ttc = (_smooth_positive_ca(clearance-D_SAFE)
               / (closing + M5_TTC_DENOM_FLOOR_MPS))
        rttc = _smooth_clip_ca(
            (TTC_CRITICAL-ttc)/(TTC_CRITICAL-TTC_MIN), 0.0, 1.0)
        risks.append(ca.vertcat(rd, rv, rttc))
    risks = ca.horzcat(*risks)
    md, mv, mt = risk_weights
    raw = (static_preference_ca(eta_f)
           + md * _smooth_max_ca(risks[0, :].T)
           + mv * _smooth_max_ca(risks[1, :].T)
           + mt * _smooth_max_ca(risks[2, :].T))
    return _smooth_clip_ca(raw, D_PREF_MIN, D_PREF_MAX)


def static_preference_ca(eta_f):
    """정적 선호거리 ``D_static``를 계산한다.

    식::

        raw = D_SAFE + m0 + m_rho*rho_obs + m_force*eta_f*rho_obs
        D_static = clip(raw, D_PREF_MIN, STATIC_PREF_CAP)

    ``eta_f`` 또는 ``RHO_OBS``가 커지면 기본 선호거리가 증가한다.
    """
    raw = D_SAFE + D_PREF_BASE_MARGIN + D_PREF_RHO_MARGIN * RHO_OBS
    raw += D_PREF_FORCE_MARGIN * eta_f * RHO_OBS
    return clip_ca(raw, D_PREF_MIN, STATIC_PREF_CAP)


def point_risk_ca(p_robot, v_robot, p_obs, v_obs, combined_radius=0.0):
    """대표점 하나의 거리·접근속도·TTC·세 위험도를 계산한다.

    정의::

        r       = p_obs - p_robot
        n       = r / ||r||
        d       = ||r|| - combined_radius
        d_dot   = n^T (v_obs - v_robot)
        v_close = max(0, -d_dot)
        TTC     = max(d-D_SAFE, 0) / (v_close + eps)
        Rd      = clip((D_INFLUENCE-d)/(D_INFLUENCE-D_SAFE), 0, 1)
        Rv      = clip(v_close/V_CLOSE_REFERENCE, 0, 1)
        RTTC    = clip((TTC_CRITICAL-TTC)/(TTC_CRITICAL-TTC_MIN), 0, 1)

    ``combined_radius``는 surface 모드에서 장애물 반지름과 로봇 대표점
    반지름의 합이다. center 모드에서는 0이다.
    """
    relative_position = p_obs - p_robot
    center_distance = ca.sqrt(ca.sumsqr(relative_position) + DISTANCE_EPS_SQ)
    radial_direction = relative_position / center_distance
    clearance = center_distance - combined_radius
    distance_rate = ca.dot(radial_direction, v_obs - v_robot)
    closing_speed = ca.fmax(0.0, -distance_rate)

    raw_ttc = ca.fmax(clearance - D_SAFE, 0.0) / (closing_speed + VELOCITY_EPS)
    ttc = ca.if_else(
        clearance <= D_SAFE,
        0.0,
        ca.if_else(
            closing_speed > VELOCITY_EPS,
            ca.fmin(raw_ttc, TTC_NUMERIC_CAP),
            TTC_NUMERIC_CAP,
        ),
    )

    distance_risk = clip_ca(
        (D_INFLUENCE - clearance) / (D_INFLUENCE - D_SAFE), 0.0, 1.0)
    velocity_risk = clip_ca(closing_speed / V_CLOSE_REFERENCE, 0.0, 1.0)
    ttc_risk = clip_ca(
        (TTC_CRITICAL - ttc) / (TTC_CRITICAL - TTC_MIN), 0.0, 1.0)
    return ca.vertcat(
        clearance, closing_speed, ttc,
        distance_risk, velocity_risk, ttc_risk,
    )


def arm_diagnostics_ca(
    points,
    velocities,
    p_obs,
    v_obs,
    eta_f,
    dynamic=True,
    combined_radii=(0.0, 0.0, 0.0),
    risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC),
):
    """link4/link6/hand 세 점의 위험을 팔 하나의 지표로 집계한다.

    동적 선호거리 식::

        D_pref = clip(D_static + M_d*max(Rd) + M_v*max(Rv)
                     + M_ttc*max(RTTC), D_PREF_MIN, D_PREF_MAX)

    반환 순서::

        [min(d), max(v_close), min(TTC), max(Rd), max(Rv), max(RTTC),
         D_pref, D_static]
    """
    if len(points) != 3 or len(velocities) != 3:
        raise ValueError("한 팔의 link4/link6/hand 점과 속도 3개가 필요합니다.")
    if len(combined_radii) != 3:
        raise ValueError("combined_radii must contain link4/link6/hand radii")

    point_risks = ca.horzcat(*[
        point_risk_ca(point, velocity, p_obs, v_obs, radius)
        for point, velocity, radius in zip(points, velocities, combined_radii)
    ])
    rd = ca.mmax(point_risks[3, :])
    rv = ca.mmax(point_risks[4, :])
    rttc = ca.mmax(point_risks[5, :])
    d_static = static_preference_ca(eta_f)
    margin_distance, margin_velocity, margin_ttc = risk_weights
    dynamic_margin = (
        margin_distance * rd + margin_velocity * rv + margin_ttc * rttc
        if dynamic else 0.0
    )
    d_pref = clip_ca(d_static + dynamic_margin, D_PREF_MIN, D_PREF_MAX)
    return ca.vertcat(
        ca.mmin(point_risks[0, :]),
        ca.mmax(point_risks[1, :]),
        ca.mmin(point_risks[2, :]),
        rd, rv, rttc, d_pref, d_static,
    )


def _clearance(point, p_obs, combined_radius):
    """대표점과 장애물 사이의 표면 여유거리 또는 중심거리를 반환한다."""
    return ca.sqrt(ca.sumsqr(point - p_obs) + DISTANCE_EPS_SQ) - combined_radius


def _clearance_penalty(points, p_obs, combined_radii, d_pref):
    """안전선 및 선호거리 침범 항을 각각 합산한다."""
    safe_violation = 0.0
    preferred_violation = 0.0
    for point, radius in zip(points, combined_radii):
        distance = _clearance(point, p_obs, radius)
        safe_violation += ca.fmax(0.0, D_SAFE - distance) ** 2
        preferred_violation += (
            ca.fmax(0.0, d_pref - distance) / (d_pref - D_SAFE)
        ) ** 2
    return (
        SAFE_VIOLATION_COST_MULT * safe_violation
        + W_PREF_FIXED * preferred_violation
    )


def arm_cost_ca(
    points,
    velocities,
    p_obs,
    v_obs,
    eta_f,
    dynamic=True,
    combined_radii=(0.0, 0.0, 0.0),
    risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC),
):
    """후보 horizon 상태에서 ``D_pref``까지 재계산하는 M5용 비용."""
    diagnostics = arm_diagnostics_ca(
        points, velocities, p_obs, v_obs, eta_f, dynamic,
        combined_radii, risk_weights)
    d_pref = (_smooth_horizon_preference_ca(
        points, velocities, p_obs, v_obs, eta_f, combined_radii, risk_weights)
        if dynamic else static_preference_ca(eta_f))
    return _clearance_penalty(points, p_obs, combined_radii, d_pref), diagnostics


def arm_cost_held_ca(
    points,
    velocities,
    p_obs,
    v_obs,
    eta_f,
    held_pref,
    dynamic=True,
    combined_radii=(0.0, 0.0, 0.0),
    risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC),
):
    """한 solve 시작 전에 계산한 ``held_pref``를 고정해 쓰는 M1~M4용 비용."""
    cost = _clearance_penalty(points, p_obs, combined_radii, held_pref)
    diagnostics = arm_diagnostics_ca(
        points, velocities, p_obs, v_obs, eta_f, dynamic,
        combined_radii, risk_weights)
    diagnostics[6] = held_pref
    return cost, diagnostics


def pass_behind_cost_ca(
    points,
    p_obs,
    v_obs,
    combined_radii,
    margin=PASS_BEHIND_MARGIN,
    min_speed=PASS_BEHIND_MIN_SPEED,
):
    """장애물 앞쪽보다 진행방향 반대쪽(-v_obs)을 선호하는 soft 비용.

    식::

        v_hat = v_obs / ||v_obs||
        s_j = v_hat^T (p_robot,j - p_obs)
        front_j = max(0, s_j + margin) / D_INFLUENCE
        J_pass = sum(moving_gate * risk_gate_j^2 * front_j^2)

    ``s_j <= -margin``이면 그 점은 장애물 뒤쪽이므로 비용이 0이다.
    장애물이 ``PASS_BEHIND_MIN_SPEED``보다 느리거나 영향반경 밖이면 꺼진다.
    """
    speed = ca.sqrt(ca.sumsqr(v_obs) + VELOCITY_EPS ** 2)
    motion_direction = v_obs / speed
    moving_gate = ca.if_else(speed >= min_speed, 1.0, 0.0)
    scale = max(float(D_INFLUENCE), 1.0e-6)
    cost = 0.0
    for point, radius in zip(points, combined_radii):
        clearance = _clearance(point, p_obs, radius)
        risk_gate = clip_ca(
            (D_INFLUENCE - clearance) / (D_INFLUENCE - D_SAFE), 0.0, 1.0)
        along_motion = ca.dot(motion_direction, point - p_obs)
        front_violation = ca.fmax(0.0, along_motion + margin) / scale
        cost += moving_gate * risk_gate ** 2 * front_violation ** 2
    return cost


def mult_error_dual_ca(
    r_i, r_j, r_i_ref, d_ji_ref, f_i, f_i_ref, eta_cop, eta_f,
):
    """CasADi용 추종·협력·힘 복합 작업오차.

    식::

        e_trac = r_i-r_i_ref
        e_cop  = (r_j-r_i)-d_ji_ref
        e_f    = (f_i-f_i_ref)/FORCE_SCALE_N
        E_motion = (1-eta_cop)e_trac - eta_cop e_cop
        E = (1-eta_f)E_motion - eta_f e_f
    """
    e_tracking = r_i - r_i_ref
    e_cooperation = (r_j - r_i) - d_ji_ref
    e_force = (f_i - f_i_ref) / FORCE_SCALE_N
    motion_error = (
        (1.0 - eta_cop) * e_tracking - eta_cop * e_cooperation
    )
    total_error = (1.0 - eta_f) * motion_error - eta_f * e_force
    return total_error, e_tracking, e_cooperation, e_force


def mult_error_np(
    r_i, r_j, r_i_ref, d_ji_ref, f_i, f_i_ref, eta_cop, eta_f,
):
    """로그/후처리용 NumPy 복합 작업오차. CasADi 식과 동일하다."""
    e_tracking = r_i - r_i_ref
    e_cooperation = (r_j - r_i) - d_ji_ref
    e_force = (f_i - f_i_ref) / FORCE_SCALE_N
    motion_error = (
        (1.0 - eta_cop) * e_tracking - eta_cop * e_cooperation
    )
    total_error = (1.0 - eta_f) * motion_error - eta_f * e_force
    return total_error, e_tracking, e_cooperation, e_force


@lru_cache(maxsize=32)
def _numeric_diagnostics(
    dynamic=True,
    combined_radii=(0.0, 0.0, 0.0),
    risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC),
):
    """그래프도 솔버와 동일한 CasADi 수식을 평가하도록 함수를 캐시한다."""
    points = ca.SX.sym("p", 3, 3)
    velocities = ca.SX.sym("v", 3, 3)
    p_obs = ca.SX.sym("p_obs", 3)
    v_obs = ca.SX.sym("v_obs", 3)
    eta_f = ca.SX.sym("eta_f")
    diagnostics = arm_diagnostics_ca(
        [points[:, index] for index in range(3)],
        [velocities[:, index] for index in range(3)],
        p_obs, v_obs, eta_f, dynamic, combined_radii, risk_weights,
    )
    suffix = abs(hash((bool(dynamic), combined_radii, risk_weights))) % 1_000_000
    return ca.Function(
        f"numeric_risk_{suffix}",
        [points, velocities, p_obs, v_obs, eta_f],
        [diagnostics],
    )


def arm_diagnostics_np(
    points,
    velocities,
    p_obs,
    v_obs,
    eta_f,
    dynamic=True,
    combined_radii=(0.0, 0.0, 0.0),
    risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC),
):
    """수치 로그용 팔 위험도. 입력 points/velocities 형상은 ``(3, 3)``."""
    combined_radii = tuple(float(value) for value in combined_radii)
    risk_weights = tuple(float(value) for value in risk_weights)
    function = _numeric_diagnostics(dynamic, combined_radii, risk_weights)
    result = function(
        np.asarray(points).T,
        np.asarray(velocities).T,
        p_obs,
        v_obs,
        eta_f,
    )
    return np.asarray(result).reshape(8)


__all__ = [
    "clip_ca",
    "static_preference_ca",
    "point_risk_ca",
    "arm_diagnostics_ca",
    "arm_diagnostics_np",
    "arm_cost_ca",
    "arm_cost_held_ca",
    "pass_behind_cost_ca",
    "mult_error_dual_ca",
    "mult_error_np",
]
