# HOTFIX: arm_cost_held_ca가 실제 제어용 함수입니다.
# arm_cost_ca는 이전 식 비교/단위검증용이며 새 solver 목적함수에서는 호출하지 않습니다.
"""[가이드 3~5] 거리·위험도·선호거리·장애물 비용의 단일 정의.

중요: 이 파일에는 w_dynamic, w_distance, w_velocity, w_ttc가 없습니다.
W_PREF_FIXED 하나만 사용합니다. 위험도는 현재 측정값으로 solver 호출 전에 계산합니다.
실제 제어용 D_pref는 한 번의 최적화 동안 고정되며 다음 호출에서 갱신됩니다.
후보 미래 상태로 계산한 위험도는 사후 진단용이고 목적함수를 바꾸지 않습니다.

기본식은 로봇 대표점 3개와 장애물 중심 간 거리이며, ``combined_radii``를
주면 장애물 반경과 로봇 대표점 등가 반경을 뺀 표면 여유거리로 바뀝니다.
D_SAFE, D_PREF, D_INFLUENCE는 선택한 거리 정의 안에서 일관되게 사용합니다.
"""
from functools import lru_cache
import casadi as ca
import numpy as np
from config import *


def clip_ca(x, lower, upper):
    """clip(x,l,u) = min(u,max(l,x)). 경계에서는 구간별 미분입니다."""
    return ca.fmin(upper, ca.fmax(lower, x))


def static_preference_ca(eta_f):
    """기존 rho/eta 기반 식에 별도 정적 상한을 적용해 동적 증가 공간 확보."""
    raw = D_SAFE + D_PREF_BASE_MARGIN + D_PREF_RHO_MARGIN * RHO_OBS
    raw += D_PREF_FORCE_MARGIN * eta_f * RHO_OBS
    return clip_ca(raw, D_PREF_MIN, STATIC_PREF_CAP)


def point_risk_ca(p_robot, v_robot, p_obs, v_obs, combined_radius=0.0):
    """한 대표점의 위험도. 반환 순서: d, v_close, TTC, Rd, Rv, RTTC.

    TTC는 '현재 방사방향 접근속도가 유지될 때 안전선까지의 시간' 근사입니다.
    실제 3차원 곡선 궤적의 충돌시각을 푸는 방정식은 아닙니다.
    이미 안전선 안이면 TTC=0; 안전선 밖에서 접근하지 않으면 큰 유한값.
    모든 분기에서 나눗셈은 유한하므로 CasADi 미분의 0/0을 피합니다.
    """
    relative_position = p_obs - p_robot
    center_distance = ca.sqrt(ca.sumsqr(relative_position) + DISTANCE_EPS_SQ)
    direction = relative_position / center_distance
    # center mode에서는 combined_radius=0. surface mode에서는
    # 장애물 반경+해당 로봇 대표점 반경을 빼서 표면 간 여유거리를 얻는다.
    d = center_distance - combined_radius
    d_dot = ca.dot(direction, v_obs - v_robot)
    closing = ca.fmax(0.0, -d_dot)
    raw_ttc = ca.fmax(d - D_SAFE, 0.0) / (closing + VELOCITY_EPS)
    ttc = ca.if_else(d <= D_SAFE, 0.0,
                    ca.if_else(closing > VELOCITY_EPS,
                               ca.fmin(raw_ttc, TTC_NUMERIC_CAP), TTC_NUMERIC_CAP))
    rd = clip_ca((D_INFLUENCE - d) / (D_INFLUENCE - D_SAFE), 0., 1.)
    rv = clip_ca(closing / V_CLOSE_REFERENCE, 0., 1.)
    rt = clip_ca((TTC_CRITICAL - ttc) / (TTC_CRITICAL - TTC_MIN), 0., 1.)
    return ca.vertcat(d, closing, ttc, rd, rv, rt)


def arm_diagnostics_ca(points, velocities, p_obs, v_obs, eta_f, dynamic=True,
                       combined_radii=(0.0, 0.0, 0.0),
                       risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC)):
    """세 대표점 j={4,6,h}의 위험도를 팔 하나의 값으로 묶습니다.

    각 종류 위험도의 최댓값을 취합니다. Rd, Rv, RTTC의 최악 점은
    서로 다를 수 있으므로 단일 점의 상태라고 해석하면 안 됩니다.
    출력: [dmin, max_vclose, min_TTC, max_Rd, max_Rv, max_RTTC, Dpref, Dstatic].
    """
    if len(points) != 3 or len(velocities) != 3:
        raise ValueError('한 팔의 link4/link6/hand 점과 속도 3개가 필요합니다.')
    if len(combined_radii) != 3:
        raise ValueError('combined_radii must contain link4/link6/hand radii')
    rs = ca.horzcat(*[point_risk_ca(p,v,p_obs,v_obs,radius)
                      for p,v,radius in zip(points,velocities,combined_radii)])
    rd, rv, rt = ca.mmax(rs[3,:]), ca.mmax(rs[4,:]), ca.mmax(rs[5,:])
    d_static = static_preference_ca(eta_f)
    md, mv, mt = risk_weights
    extra = md*rd + mv*rv + mt*rt if dynamic else 0.0
    d_pref = clip_ca(d_static + extra, D_PREF_MIN, D_PREF_MAX)
    return ca.vertcat(ca.mmin(rs[0,:]), ca.mmax(rs[1,:]), ca.mmin(rs[2,:]),
                      rd, rv, rt, d_pref, d_static)


def arm_cost_ca(points, velocities, p_obs, v_obs, eta_f, dynamic=True,
                combined_radii=(0.0, 0.0, 0.0),
                risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC)):
    """[가이드 5] 안전 침범 비용 + 고정배율 선호거리 비용.

    선호거리 밖이면 선호 비용 0, 안전선에서 점 하나당 선호 비용 약 1.
    안전 비용은 [m²], 선호 비용은 무차원: C_safe는 이 스케일을 맞추는 튜닝값.
    이 함수만으로 hard safety는 보장되지 않습니다.
    """
    diag = arm_diagnostics_ca(points, velocities, p_obs, v_obs, eta_f, dynamic,
                              combined_radii, risk_weights)
    d_pref = diag[6]
    j_safe, j_pref = 0., 0.
    for point, radius in zip(points, combined_radii):
        distance = ca.sqrt(ca.sumsqr(point-p_obs) + DISTANCE_EPS_SQ) - radius
        j_safe += ca.fmax(0., D_SAFE-distance)**2
        j_pref += (ca.fmax(0., d_pref-distance)/(d_pref-D_SAFE))**2
    return SAFE_VIOLATION_COST_MULT*j_safe + W_PREF_FIXED*j_pref, diag


@lru_cache(maxsize=32)
def _numeric_diagnostics(dynamic=True, combined_radii=(0.0, 0.0, 0.0),
                         risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC)):
    """그래프도 솔버와 같은 CasADi 식을 수치 평가합니다. 별도 위험도 공식 없음."""
    points, velocities = ca.SX.sym('p',3,3), ca.SX.sym('v',3,3)
    po, vo, ef = ca.SX.sym('po',3), ca.SX.sym('vo',3), ca.SX.sym('ef')
    diag=arm_diagnostics_ca([points[:,j] for j in range(3)],
                            [velocities[:,j] for j in range(3)],po,vo,ef,dynamic,
                            combined_radii, risk_weights)
    suffix = abs(hash((bool(dynamic), combined_radii, risk_weights))) % 1000000
    return ca.Function(f'numeric_risk_{suffix}',[points,velocities,po,vo,ef],[diag])


def arm_diagnostics_np(points, velocities, p_obs, v_obs, eta_f, dynamic=True,
                       combined_radii=(0.0, 0.0, 0.0),
                       risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC)):
    """points/velocities shape=(3개 점, xyz). 큰 TTC는 그래프에서만 잘라 표시."""
    combined_radii = tuple(float(x) for x in combined_radii)
    risk_weights = tuple(float(x) for x in risk_weights)
    return np.asarray(_numeric_diagnostics(dynamic, combined_radii, risk_weights)(np.asarray(points).T,
                      np.asarray(velocities).T,p_obs,v_obs,eta_f)).reshape(8)


def arm_cost_held_ca(points, velocities, p_obs, v_obs, eta_f, held_pref, dynamic=True,
                     combined_radii=(0.0, 0.0, 0.0),
                     risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC)):
    """HOTFIX 제어용 비용: held_pref는 외부 입력 P, X/U에 의존하지 않음.

    기존 위험도 관련 함수는 진단을 위해 유지하지만 반환 비용에 연결하지 않습니다.
    그러므로 NLP가 미분하는 것은 기존과 같은 거리 기반 안전/선호 침범비용입니다.
    반환 diag의 6번은 실제 적용한 held_pref이며, 나머지 위험도는 예측 진단값입니다.
    """
    j_safe,j_pref=0.,0.
    for point, radius in zip(points, combined_radii):
        d=ca.sqrt(ca.sumsqr(point-p_obs)+DISTANCE_EPS_SQ)-radius
        j_safe+=ca.fmax(0.,D_SAFE-d)**2
        j_pref+=(ca.fmax(0.,held_pref-d)/(held_pref-D_SAFE))**2
    diag=arm_diagnostics_ca(points,velocities,p_obs,v_obs,eta_f,dynamic,
                            combined_radii,risk_weights)
    diag[6]=held_pref
    return SAFE_VIOLATION_COST_MULT*j_safe+W_PREF_FIXED*j_pref,diag
