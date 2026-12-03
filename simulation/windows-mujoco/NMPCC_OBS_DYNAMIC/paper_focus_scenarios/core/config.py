"""STEP3의 유일한 설정 파일. 다른 시나리오 dict가 뒤에서 값을 덮어쓰지 않습니다.
최신 첨부 P4 설정을 기준으로 새로 바뀐 값은 주석에 명시했습니다.
config 수정 후 프로그램을 재시작해야 CasADi 그래프가 새 값으로 재생성됩니다.
"""
import numpy as np

# ============================================================
# 1. 장애물 거리와 동적 위험도
# ============================================================
# 중심거리 기준 안전선 [m]. 기본값에서는 hard 제약이 아니라 soft 침범비용.
D_SAFE = 0.07
# 거리 위험도 Rd가 0이 되는 외곽 거리 [m]. 물체의 물리 반지름 아님.
D_INFLUENCE = 0.24
# 선호거리 하한 [m]. 분모 Dpref-Dsafe가 양수가 되게 설정.
D_PREF_MIN = 0.105
# 동적 선호거리 상한 [m]. 최신 첨부 파일의 0.230 유지.
D_PREF_MAX = 0.23
# P4 원본 정적거리 식 유지: cap=0.230, rho=.6에서 실제 Dstatic=.192 m.
STATIC_PREF_CAP = 0.23
# 기본 여유거리 m0 [m].
D_PREF_BASE_MARGIN = 0.035
# 장애물 종류 위험 rho_obs에 곱할 여유거리 m_rho [m].
D_PREF_RHO_MARGIN = 0.145
# eta_f*rho_obs에 곱할 여유거리 m_force [m].
D_PREF_FORCE_MARGIN = 0.03
# Rd=1일 때 선호거리에 더할 거리 [m].
M_DISTANCE = 0.015
# Rv=1일 때 선호거리에 더할 거리 [m].
M_VELOCITY = 0.025
# RTTC=1일 때 선호거리에 더할 거리 [m].
M_TTC = 0.04
# Rv를 정규화할 접근속도 [m/s].
V_CLOSE_REFERENCE = 0.5
# TTC 위험도 1의 시간 경계 [s].
TTC_MIN = 0.3
# TTC 위험도 0의 시간 경계 [s].
TTC_CRITICAL = 2.0
# sqrt(norm²+eps²)의 작은 항 [m²]. 중심 일치에서 미분 특이점 방지.
DISTANCE_EPS_SQ = 1e-08
# TTC 분모의 작은 항 [m/s].
VELOCITY_EPS = 1e-08
# 비접근 상태에서 inf 대신 최적화에 쓰는 큰 유한값 [s].
TTC_NUMERIC_CAP = 1000000.0
# 모든 팔/시간/예측단계에 동일한 선호비용 배율. 동적 w 계산 없음.
W_PREF_FIXED = 1.0
# 양팔 장애물 비용 전체에 곱하는 고정 배율 W_obs.
OBS_WEIGHT = 85000.0
# 안전선 침범거리 제곱에 곱하는 고정 배율 C_safe.
SAFE_VIOLATION_COST_MULT = 160.0
# False이면 미래 장애물 위치는 쓰되 선호거리는 정적 기준값.
DYNAMIC_DISTANCE_ENABLED = True
# 사람/박스 등 장애물 종류의 수작업 위험 계수 [0,1]. 카메라 추론 아님.
RHO_OBS = 0.6
# 협력 대상 물체의 안정성 중요도 [0,1]. 실제 무게/크기 추정치 아님.
RHO_OBJ = 0.7

# ============================================================
# 2. 어떤 목적함수를 합산할지
# ============================================================
# 장애물 비용을 총목적함수에 합산할지.
USE_OBSTACLE_COST = True
# True이면 대표점 중심거리>=Dsafe 제약을 모든 k와 terminal에 추가.
USE_HARD_SAFETY_CONSTRAINT = False
# 상대 위치/상대 속도 비용 활성화.
USE_RELATIVE_OBJECT_STABILITY_COST = True
# 토크 변화량 비용 활성화. 논문 본문의 항과 별개인 기존 코드 항.
USE_FORCE_SMOOTH_TORQUE_DELTA_COST = True
# 힘 오차/힘 변화량 비용 활성화. eta_f=0이어도 켜져 있으면 남음.
USE_FORCE_STABILITY_COST = True
# 원본 1.2 -> 이번 버전 0. 위험도에 따른 토크 비용 가중치 변조도 제거.
BETA_RISK_FOR_SMOOTH = 0.0

# ============================================================
# 3. 작업/협력/토크/힘 비용 계수
# ============================================================
# 복합 작업 오차 E 제곱의 고정 가중치.
W_E = 900.0
# 연속 예측단계의 E 차분/dt 제곱 가중치.
W_EDOT = 18.0
# 관절 속도 제곱 가중치.
W_QDOT = 4.0
# 마지막 상태의 작업/상대위치/장애물 비용 배율.
W_TERMINAL = 12.0
# 상대 위치 오차의 기본 가중치.
W_REL = 260.0
# 협력지수에 따른 상대위치 배율 1+A_rel*eta_cop.
A_REL = 2.0
# 상대 속도 오차 기본 가중치.
W_VREL = 14.0
# 협력지수에 따른 상대속도 배율.
A_VREL = 2.0
# rho_obj에 따른 상대/힘 안정화 비용 배율.
A_OBJ_STABILITY = 2.0
# 인접 토크 명령 차이 제곱의 기본 가중치. /dt를 하지 않음.
W_DTAU = 0.0022
# eta_f에 따른 토크 변화량 비용 배율 계수.
A_TAU = 4.0
# rho_obj에 따른 토크 변화량 비용 배율 계수.
A_OBJ_TAU = 2.0
# 힘 오차 제곱의 기본 가중치.
W_FORCE_STABLE = 0.14
# 힘 변화량 제곱의 기본 가중치. /dt를 하지 않음.
W_DFORCE = 0.055
# eta_f에 따른 힘 안정화 비용 배율 계수.
A_FORCE_STABLE = 4.0
# 복합오차의 힘을 나누는 경험적 정규화 기준 [N]. 차원상 물리 변위 변환은 아님.
FORCE_SCALE_N = 15.0

# ============================================================
# 4. 가상 환경과 목표 힘
# ============================================================
# 가상 스프링 환경 강성 [N/m]. 힘 f=Kenv(renv-r).
K_ENV = np.array([[80.0, 0.0, 0.0], [0.0, 80.0, 0.0], [0.0, 0.0, 80.0]], dtype=float)
# 가상 환경힘을 예측 동역학에 포함.
USE_ENV_FORCE_IN_MPC = True
# 가상 환경힘을 MuJoCo에 외력으로 적용. 센서 측정 힘 아님.
USE_ENV_FORCE_IN_PLANT = True
# 왼팔 목표 힘 [N].
F_REF_LEFT = np.array([0.0, 0.0, 0.0], dtype=float)
# 오른팔 목표 힘 [N].
F_REF_RIGHT = np.array([0.0, 0.0, 0.0], dtype=float)

# ============================================================
# 5. 예측간격과 실패 검사
# ============================================================
# 미래 입력 단계 수 N. 상태/장애물 표본은 N+1개.
MPC_N = 7
# 예측 동역학의 간격 [s]. 실제 solve 호출간격과 구별.
MPC_DT = 0.05
# MuJoCo physics step 몇 번마다 NLP를 다시 풀지.
SOLVE_EVERY = 8
# NLP 최대 반복수. 실제 시간 마감 보장값 아님.
IPOPT_MAX_ITER = 180
# IPOPT 수렴 허용오차.
IPOPT_TOL = 0.0001
# 성공 해를 적용하기 전 검사하는 최대 제약 위반 허용치.
SOLUTION_FEASIBILITY_TOL = 0.001
# 시뮬레이션 실패 대응 시 관절속도 감쇠 배율. 안전 제어 인증값 아님.
FALLBACK_DAMPING = 4.0
# 이 횟수 연속 실패 시 시뮬레이션 중단/로그 저장.
MAX_CONSECUTIVE_FAILURES = 5

# ============================================================
# 6. 장애물 궤적
# ============================================================
# False이면 고정 장애물. True이면 사인 왕복.
DYNAMIC_OBSTACLE_ENABLED = True
# 각 start-target 선분의 교차 위치 비율.
DYNAMIC_CROSS_FRACTION = 0.5
# 두 교차점 밖으로 추가 이동하는 편도 거리 [m].
DYNAMIC_SWEEP_EXTRA = 0.12
# 한쪽 끝에서 다른 끝까지 사인 이동시간 [s]. 주기는 이 값의 두 배.
DYNAMIC_SWEEP_DURATION = 4.0
# 동적 장애물을 끌 때 사용하는 수동 중심 좌표 [m].
OBSTACLE_WORLD = np.array([0.435, -0.225, 0.555], dtype=float)
# 정적 장애물 위치 선택 방식.
OBSTACLE_MODE = 'manual_world'
# 목표점 중간 위치 모드에서 추가할 변위 [m].
OBSTACLE_LATERAL_OFFSET = np.array([0.0, 0.0, 0.0], dtype=float)

# ============================================================
# 7. 로봇/목표/관절 제한
# ============================================================
# 왼팔 초기 IK 관절각 seed [rad].
Q_HOME_LEFT = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=float)
# 오른팔 초기 IK seed [rad].
Q_HOME_RIGHT = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=float)
# 관절각 하한 [rad].
Q_MIN_SINGLE = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=float)
# 관절각 상한 [rad].
Q_MAX_SINGLE = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=float)
# 관절속도 절댓값 상한 [rad/s].
QDOT_MAX_SINGLE = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5], dtype=float)
# 양팔 토크 절댓값 상한 [N m].
TAU_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0, 87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=float)
# hand 프레임에서 실제 사용 EE tip까지의 위치 [m].
EE_LOCAL_OFFSET_IN_HAND = np.array([0.0, 0.0, 0.1034], dtype=float)
# 왼팔 EE 시작 좌표 [m], world 프레임.
LEFT_START_WORLD = np.array([0.22, -0.28, 0.52], dtype=float)
# 오른팔 EE 시작 좌표 [m].
RIGHT_START_WORLD = np.array([0.22, 0.28, 0.52], dtype=float)
# 왼팔 EE 목표 좌표 [m].
LEFT_REF_WORLD = np.array([0.73, -0.17, 0.605], dtype=float)
# 오른팔 EE 목표 좌표 [m].
RIGHT_REF_WORLD = np.array([0.73, 0.17, 0.605], dtype=float)
# 왼팔 가상 환경 기준점-목표점 [m].
LEFT_ENV_OFFSET_FROM_REF = np.array([0.0, 0.0, 0.0], dtype=float)
# 오른팔 환경 기준점-목표점 [m].
RIGHT_ENV_OFFSET_FROM_REF = np.array([0.0, 0.0, 0.0], dtype=float)
# 수동목표 모드가 아닐 때 시작점에 더할 목표 이동 [m].
LEFT_REF_OFFSET_FROM_INIT = np.array([0.16, 0.16, -0.015], dtype=float)
# 오른팔 상대 목표 이동 [m].
RIGHT_REF_OFFSET_FROM_INIT = np.array([0.16, -0.16, -0.015], dtype=float)
# manual_ee_xyz: IK로 시작 EE 좌표를 맞춤.
START_POINT_MODE = 'manual_ee_xyz'
# manual_world: 고정 world 목표 좌표 사용.
TASK_POINT_MODE = 'manual_world'
# 시작 위치 역기구학의 damping.
START_IK_DAMPING = 0.045
# 시작 위치 IK 최대 반복수.
START_IK_MAX_ITER = 250
# IK 관절 보정량 배율.
START_IK_STEP_SCALE = 0.75
# 시작 EE 위치 IK 허용오차 [m].
START_IK_TOL = 0.004
# 초기 finger 관절 열림량 [m].
GRIPPER_OPEN_Q = 0.04
# XML의 gripper actuator 입력값.
GRIPPER_CTRL = 255.0

# ============================================================
# 8. 시간별 작업 지수
# ============================================================
# 기본 실험 시뮬레이션 시간 [s]. --seconds로 덮어쓰기 가능.
MAX_SIM_TIME = 8.0
# Tracking에서 Cooperation으로 전환할 시작 시각 [s].
T_TRACK_END = 0.0
# Cooperation에서 Force로 전환할 시작 시각 [s].
T_COOP_END = 8.0
# 지수 전환을 smoothstep으로 보간하는 기간 [s].
ETA_RAMP_TIME = 0.1
# 해당 시간 구간의 협력지수 [0,1]. 현재 P4의 세 구간 모두 0.80.
ETA_COP_TRACK = 0.8
# 해당 시간 구간의 협력지수 [0,1]. 현재 P4의 세 구간 모두 0.80.
ETA_COP_COOP = 0.8
# 해당 시간 구간의 협력지수 [0,1]. 현재 P4의 세 구간 모두 0.80.
ETA_COP_FORCE = 0.8
# 해당 시간 구간의 힘지수 [0,1]. 현재 세 구간 모두 0.0.
ETA_F_TRACK = 0.0
# 해당 시간 구간의 힘지수 [0,1]. 현재 세 구간 모두 0.0.
ETA_F_COOP = 0.0
# 해당 시간 구간의 힘지수 [0,1]. 현재 세 구간 모두 0.0.
ETA_F_FORCE = 0.0

# 관절별 토크 크기 비용. 양팔에 같은 7x7 대각행렬을 적용합니다.
R_TAU_SINGLE = np.diag([5e-4,5e-4,5e-4,6e-4,2.2e-3,2.2e-3,2.2e-3])
R_TAU = np.block([[R_TAU_SINGLE,np.zeros((7,7))],[np.zeros((7,7)),R_TAU_SINGLE]])

def validate_config():
    """구간 폭/분모/계수 설정 오류를 최적화 전에 검출합니다."""
    if not D_SAFE < D_PREF_MIN <= STATIC_PREF_CAP <= D_PREF_MAX <= D_INFLUENCE:
        raise ValueError('Dsafe < Dmin <= static cap <= Dmax <= Dinfluence required')
    if not V_CLOSE_REFERENCE > 0 or not 0 <= TTC_MIN < TTC_CRITICAL < TTC_NUMERIC_CAP:
        raise ValueError('Invalid speed/TTC normalization')
    if min(M_DISTANCE,M_VELOCITY,M_TTC,W_PREF_FIXED,OBS_WEIGHT,SAFE_VIOLATION_COST_MULT) < 0:
        raise ValueError('Margins and weights must be nonnegative')
    if BETA_RISK_FOR_SMOOTH != 0:
        raise ValueError('이 버전은 위험도-토크 가중치 연결을 제거했습니다.')
validate_config()
