"""사용자가 수정하는 단 하나의 동적 NMPCC 실험 설정 파일.

사용법
------
1. 반드시 실행 파일과 **같은 폴더의 이 파일**을 수정한다.
2. 저장한 뒤 실행 중인 Python/MuJoCo 창을 완전히 닫고 다시 실행한다.
3. 시작 로그의 ``[CONFIG FILE]``과 ``[Effective targets]``를 확인한다.
4. 목표 좌표를 크게 바꿀 때는 ``[Target IK check]``도 확인한다.

중요
----
* ``LEFT_REF_WORLD[..., 2] = 1.8``처럼 도달영역 밖의 값을 넣어도 최적화기는
  목표 숫자를 받는다. 하지만 로봇은 관절한계 안에서 가능한 곳까지만 움직인다.
  그래서 본 수정본은 시뮬레이션 전에 목표 IK 오차를 검사한다.
* 값을 키웠을 때/줄였을 때의 일반적인 효과를 각 항목 바로 위에 적었다.
* 핵심 수식 자체는 ``core_nmpcc_equations.py``에 분리되어 있다.
"""
from pathlib import Path

import numpy as np

# 실행 로그에 실제로 import된 설정 파일의 절대경로를 표시할 때 사용한다.
CONFIG_FILE = Path(__file__).resolve()

# ============================================================
# 0. 기본 실행 선택
# ============================================================
# run_step3.py에서 옵션을 생략했을 때 사용할 시나리오 이름.
DEFAULT_SCENARIO = 'S2_SMALL_FAST'
# 옵션을 생략했을 때 사용할 비교방법. M3는 현재 위험을 solve 동안 고정한다.
DEFAULT_METHOD = 'M4_NO_RV_ABLATION'
# 'surface': 물체 반경을 뺀 표면 여유거리, 'center': 중심거리.
# 실제 크기 비교에는 surface가 권장된다.
DEFAULT_GEOMETRY = 'surface'

# ============================================================
# 1. 장애물 거리와 동적 위험도
# ============================================================
# 현재 거리 튜닝 프로파일. 결과 summary에 저장해 이전 결과와 섞이지 않게 한다.
DISTANCE_PROFILE_NAME = 'compact_v1'
# 안전 여유거리 [m]. 기존 0.05에서 0.04로 낮춰 큰 장애물의 과회피를 줄였다.
# surface 모드에서는 물체 표면 사이 거리, center 모드에서는 중심거리다.
D_SAFE = 0.04
# 거리 위험도 Rd가 0이 되는 외곽 [m]. 키우면 더 먼 장애물에도 반응한다.
D_INFLUENCE = 0.20
# D_pref 하한 [m]. 키우면 모든 상황의 최소 회피 여유가 커진다.
D_PREF_MIN = 0.08
# D_pref 상한 [m]. 키우면 위험할 때 더 크게 우회할 수 있으나 과회피가 커진다.
D_PREF_MAX = 0.18
# 정적 D_pref 상한 [m]. 낮추면 동적 위험항이 증가시킬 수 있는 공간이 커진다.
STATIC_PREF_CAP = 0.16
# 기본 여유 m0 [m]. 키우면 장애물 종류/속도와 무관한 기본 간격이 커진다.
D_PREF_BASE_MARGIN = 0.025
# 장애물 종류 위험도에 대한 거리 증가량 [m]. 키우면 RHO_OBS 영향이 커진다.
D_PREF_RHO_MARGIN = 0.115
# 힘 작업 중 추가 거리 [m]. 키우면 eta_f가 큰 구간에서 더 멀리 피한다.
D_PREF_FORCE_MARGIN = 0.02
# Rd=1일 때 추가할 거리 [m]. 키우면 가까워짐에 더 민감해진다.
M_DISTANCE = 0.012
# Rv=1일 때 추가할 거리 [m]. 키우면 빠른 접근에 더 민감해진다.
M_VELOCITY = 0.018
# RTTC=1일 때 추가할 거리 [m]. 키우면 충돌까지 남은 시간이 짧을 때 더 멀리 피한다.
M_TTC = 0.03
# Rv=1이 되는 기준 접근속도 [m/s]. 낮추면 같은 접근속도의 위험도가 더 커진다.
V_CLOSE_REFERENCE = 0.5
# 이 시간 이하에서 RTTC=1. 키우면 TTC 위험을 더 보수적으로 본다.
TTC_MIN = 0.3
# 이 시간 이상에서 RTTC=0. 키우면 더 먼 미래 충돌에도 반응한다.
TTC_CRITICAL = 2.0
# sqrt(norm²+eps²)의 작은 항 [m²]. 중심 일치에서 미분 특이점 방지.
DISTANCE_EPS_SQ = 1e-08
# TTC 분모의 작은 항 [m/s].
VELOCITY_EPS = 1e-08
# 비접근 상태에서 inf 대신 최적화에 쓰는 큰 유한값 [s].
TTC_NUMERIC_CAP = 1000000.0
# 핵심 식 모듈에서 M5 위험식을 직접 평가할 때 쓰는 smooth 근사 폭.
# 실제 NMPCC는 직전 예측궤도로 단계별 D_pref를 먼저 계산해 파라미터로 넣는다.
M5_SMOOTH_EPS = 1.0e-4
# 핵심 식 모듈의 직접 평가용 TTC 분모 하한. 정지 부근의 미분 폭주를 막는다.
M5_TTC_DENOM_FLOOR_MPS = 0.02
# 선호거리 침범 비용 배율. 키우면 D_pref 바깥을 유지하려는 힘이 강해진다.
W_PREF_FIXED = 1.0
# 장애물 비용 전체 배율. 키우면 목표 추종보다 회피가 우선된다.
OBS_WEIGHT = 50000.0
# D_SAFE 침범 비용 배율. 키우면 안전선 침범을 강하게 억제한다.
SAFE_VIOLATION_COST_MULT = 160.0
# False이면 미래 장애물 위치는 쓰되 선호거리는 정적 기준값.
DYNAMIC_DISTANCE_ENABLED = True
# 장애물 종류 위험 [0,1]. 키우면 정적 선호거리가 커진다. 카메라 추론값은 아니다.
RHO_OBS = 0.6
# 협력 물체 안정성 중요도 [0,1]. 키우면 상대위치·토크·힘 안정화 항이 강해진다.
RHO_OBJ = 0.7

# ============================================================
# 2. 어떤 목적함수를 합산할지
# ============================================================
# False이면 장애물 비용 전체를 제거한다. 안전성 비교용 외에는 True 권장.
USE_OBSTACLE_COST = True
# 이동 장애물의 진행방향 앞쪽보다 뒤쪽(-v_obs 방향) 우회를 선호하는 soft cost.
# 기본 프로젝트 동작은 보존하고, 논문 전용 실행기가 import 전에 True로 켭니다.
USE_PASS_BEHIND_COST = False
# pass-behind 상대 가중치. 키우면 장애물 진행방향 반대편 우회 성향이 강해진다.
PASS_BEHIND_WEIGHT = 0.04
# 장애물 뒤쪽 진행축 여유 [m]. 키우면 더 확실히 뒤로 돌지만 경로가 길어진다.
PASS_BEHIND_MARGIN = 0.04
# 이 속도 미만에서는 방향 비용을 끈다 [m/s]. 키우면 저속 장애물에 덜 반응한다.
PASS_BEHIND_MIN_SPEED = 0.02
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
# 복합 작업오차 E 가중치. 키우면 목표/협력 추종이 강해져 회피 여유가 줄 수 있다.
W_E = 900.0
# 작업오차 변화율 가중치. 키우면 움직임이 매끄러워지지만 반응이 느려질 수 있다.
W_EDOT = 18.0
# 관절속도 가중치. 키우면 느리고 보수적으로 움직인다.
W_QDOT = 4.0
# horizon 마지막 상태 배율. 키우면 예측 끝의 목표/안전을 더 중요하게 본다.
W_TERMINAL = 12.0
# 양팔 상대위치 가중치. 키우면 물체 형상을 더 유지하지만 개별 회피 자유가 줄어든다.
W_REL = 260.0
# 협력지수에 따른 상대위치 배율 1+A_rel*eta_cop.
A_REL = 2.0
# 양팔 상대속도 가중치. 키우면 두 팔 속도가 더 동기화된다.
W_VREL = 14.0
# 협력지수에 따른 상대속도 배율.
A_VREL = 2.0
# rho_obj에 따른 상대/힘 안정화 비용 배율.
A_OBJ_STABILITY = 2.0
# 토크 변화량 가중치. 키우면 토크가 부드러워지나 급한 회피 반응이 약해진다.
W_DTAU = 0.0022
# eta_f에 따른 토크 변화량 비용 배율 계수.
A_TAU = 4.0
# rho_obj에 따른 토크 변화량 비용 배율 계수.
A_OBJ_TAU = 2.0
# 힘 오차 가중치. 키우면 F_REF를 더 강하게 추종한다.
W_FORCE_STABLE = 0.14
# 힘 변화량 가중치. 키우면 가상 접촉력이 더 매끄러워진다.
W_DFORCE = 0.055
# eta_f에 따른 힘 안정화 비용 배율 계수.
A_FORCE_STABLE = 4.0
# 복합오차의 힘을 나누는 경험적 정규화 기준 [N]. 차원상 물리 변위 변환은 아님.
FORCE_SCALE_N = 15.0
# terminal 상대위치 항에만 곱하는 추가 배율. 키우면 끝점에서 양팔 간격 유지가 강해진다.
TERMINAL_RELATIVE_SCALE = 0.35

# ============================================================
# 4. 가상 환경과 목표 힘
# ============================================================
# 가상 스프링 강성 [N/m]. 키우면 같은 위치 오차에서 가상 힘이 커진다.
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
# 미래 입력 단계 수 N. 키우면 더 멀리 보지만 NLP 크기와 계산시간이 증가한다.
MPC_N = 7
# 예측 간격 [s]. 키우면 같은 N에서 더 멀리 보지만 이산화 오차가 커진다.
MPC_DT = 0.05
# 물리 step 몇 번마다 재최적화할지. 키우면 계산량은 줄고 반응은 느려진다.
SOLVE_EVERY = 8
# IPOPT 최대 반복수. 키우면 어려운 문제의 성공률은 오르나 solve가 길어질 수 있다.
IPOPT_MAX_ITER = 180
# IPOPT 수렴오차. 작을수록 정밀하지만 계산시간이 늘 수 있다.
IPOPT_TOL = 0.0001
# acceptable 종료 기준. 작을수록 엄격하다.
IPOPT_ACCEPTABLE_TOL = 0.001
# warm-start bound 내부로 미는 값. 지나치게 작으면 수치 불안정이 생길 수 있다.
IPOPT_WARM_START_BOUND_PUSH = 1.0e-6
# warm-start multiplier용 내부 여유.
IPOPT_WARM_START_MULT_BOUND_PUSH = 1.0e-6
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

# ------------------------------------------------------------
# 일반 S1~S6 장애물 시나리오: 여기의 값이 benchmark_scenarios.py로 전달된다.
# ------------------------------------------------------------
# speed_mps를 키우면 접근이 빨라지고 TTC가 짧아진다.
# radius_m을 키우면 surface 모드의 실제 여유거리가 감소한다.
# duration_s는 기본 실행시간이며 --seconds가 있으면 명령행 값이 우선한다.
# random_* 범위는 S6에서만 사용한다. 범위를 넓히면 Monte-Carlo 난도가 다양해진다.
SCENARIO_CONFIG = {
    'S1_SMALL_SLOW': dict(
        description='작은 장애물(r=0.05 m), 느린 등속 횡단(v=0.065 m/s)',
        motion='constant_velocity', speed_mps=0.065, radius_m=0.05,
        duration_s=12.0, seed=20261003),
    'S2_SMALL_FAST': dict(
        description='작은 장애물(r=0.05 m), 빠른 등속 횡단(v=0.145 m/s)',
        motion='constant_velocity', speed_mps=0.145, radius_m=0.05,
        duration_s=8.0, seed=20261003),
    'S3_LARGE_SLOW': dict(
        description='큰 장애물(r=0.09 m), 느린 등속 횡단(v=0.065 m/s)',
        motion='constant_velocity', speed_mps=0.065, radius_m=0.09,
        duration_s=12.0, seed=20261003),
    'S4_LARGE_FAST': dict(
        description='큰 장애물(r=0.09 m), 빠른 등속 횡단(v=0.145 m/s)',
        motion='constant_velocity', speed_mps=0.145, radius_m=0.09,
        duration_s=8.0, seed=20261003),
    'S5_STOP_AND_GO': dict(
        description='중간에서 정지 후 재출발',
        motion='stop_and_go', speed_mps=0.16, radius_m=0.08,
        duration_s=9.0, seed=20261003,
        stop_start_s=2.2, stop_duration_s=1.5),
    'S6_RANDOM_MONTE_CARLO': dict(
        description='반경·속도·횡오프셋·구간가속도를 seed로 표본화',
        motion='random_acceleration', speed_mps=0.10, radius_m=0.08,
        duration_s=10.0, seed=20261003,
        random_radius_range_m=(0.05, 0.12),
        random_speed_range_mps=(0.065, 0.25),
        random_lateral_range_m=(-0.05, 0.05),
        random_acceleration_limit_mps2=0.15,
        random_acceleration_update_s=0.5,
        random_max_speed_mps=0.30),
}

# ------------------------------------------------------------
# M1~M5 비교방법: 미래예측과 D_pref 정책을 독립적으로 선택한다.
# ------------------------------------------------------------
# risk_weights_m=(M_DISTANCE, M_VELOCITY, M_TTC)에 해당하며 단위는 [m].
# 각 값을 키우면 해당 위험이 1일 때 D_pref에 더하는 거리가 커진다.
METHOD_CONFIG = {
    'M1_CURRENT_SNAPSHOT': dict(
        description='현재 위치만 사용하고 horizon에서 장애물 정지 가정',
        prediction_policy='current_hold', preference_mode='static',
        risk_weights_m=(M_DISTANCE, M_VELOCITY, M_TTC),
        uncertainty_growth_mps=0.0),
    'M2_CV_STATIC_PREF': dict(
        description='등속 미래 위치열 + 정적 D_pref',
        prediction_policy='constant_velocity', preference_mode='static',
        risk_weights_m=(M_DISTANCE, M_VELOCITY, M_TTC),
        uncertainty_growth_mps=0.0),
    'M3_V3_FULL_HELD': dict(
        description='등속 미래열 + 현재 Rd/Rv/RTTC D_pref를 solve 동안 고정',
        prediction_policy='constant_velocity', preference_mode='held_current',
        risk_weights_m=(M_DISTANCE, M_VELOCITY, M_TTC),
        uncertainty_growth_mps=0.0),
    'M4_NO_RV_ABLATION': dict(
        description='등속 미래열 + 현재 Rd/RTTC D_pref 고정(Rv 제거)',
        prediction_policy='constant_velocity', preference_mode='held_current',
        risk_weights_m=(M_DISTANCE, 0.0, M_TTC),
        uncertainty_growth_mps=0.0),
    'M5_HORIZON_RISK': dict(
        description='직전 예측궤도로 각 단계 Rd/RTTC와 D_pref를 순차 재계산',
        prediction_policy='constant_velocity', preference_mode='horizon',
        risk_weights_m=(M_DISTANCE, 0.0, M_TTC),
        uncertainty_growth_mps=0.0),
}

# ------------------------------------------------------------
# CBF-Guided MPC 논문 재현용 결정론적 장애물 시나리오
# run_cbf_guided_mpc_paper_scenarios.py가 아래 값을 읽습니다.
# dimensions_m 순서: (world X 길이, world Z 높이, 진행방향 Y 두께) [m]
# radius_m: 충돌비용 계산에 쓰는 보수적 외접구 반지름 [m]
# speed_mps: +Y 방향 일정 속도 [m/s]
# duration_s: 이 케이스의 기본 시뮬레이션 시간 [s]
PAPER_CASE_ORDER = (
    'B1_SMALL_SLOW', 'B2_SMALL_FAST', 'B3_LARGE_SLOW', 'B4_LARGE_FAST')
PAPER_CASE_DATA = {
    'B1_SMALL_SLOW': {
        'speed_mps': 0.065, 'radius_m': 0.0866,
        'dimensions_m': (0.10, 0.10, 0.10), 'vertical_size_m': 0.10,
        'duration_s': 19.0,
    },
    'B2_SMALL_FAST': {
        'speed_mps': 0.145, 'radius_m': 0.0866,
        'dimensions_m': (0.10, 0.10, 0.10), 'vertical_size_m': 0.10,
        'duration_s': 8.0,
    },
    'B3_LARGE_SLOW': {
        'speed_mps': 0.065, 'radius_m': 0.1965,
        'dimensions_m': (0.22, 0.32, 0.06), 'vertical_size_m': 0.32,
        'duration_s': 19.0,
    },
    'B4_LARGE_FAST': {
        'speed_mps': 0.145, 'radius_m': 0.1965,
        'dimensions_m': (0.22, 0.32, 0.06), 'vertical_size_m': 0.32,
        'duration_s': 9.0,
    },
}
# nominal path 교차점보다 진행방향 반대쪽/앞쪽으로 확보할 거리 [m].
PAPER_PRE_CROSS_MARGIN_M = 0.27
PAPER_POST_CROSS_MARGIN_M = 0.45
# None이면 실제 박스 윗면과 외접구 윗면을 맞추도록 자동으로 Z를 내립니다.
# 수동 조정하려면 예: -0.08처럼 nominal 교차 높이에 더할 값을 입력합니다 [m].
PAPER_Z_OFFSET_M = None
# 논문 시나리오 전용 예측 설정. 일반 run_step3의 MPC_N/MPC_DT와 분리합니다.
PAPER_MPC_N = 10
PAPER_MPC_DT = 0.07

# ============================================================
# 7. 로봇/목표/관절 제한
# ============================================================
# 링크 대표점을 구/캡슐처럼 보수적으로 근사하는 반경 [m].
# 키우면 surface 여유거리가 감소해 더 일찍 회피한다.
ROBOT_POINT_RADII_M = (0.045, 0.050, 0.055)  # link4, link6, hand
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
# 왼팔 EE 목표 좌표 [m]. x/y/z는 world 좌표다.
# 너무 먼 값을 넣으면 숫자는 반영되지만 Panda가 도달할 수 없어 오차가 남는다.
LEFT_REF_WORLD = np.array([0.73, -0.17, 0.605], dtype=float)
# 오른팔 EE 목표 좌표 [m]. z=1.8 m는 현재 설치에서 일반적으로 도달 불가능하다.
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
# 목표점도 실제 IK로 미리 검사할지. False이면 검사 없이 기존처럼 실행한다.
CHECK_TARGET_REACHABILITY = True
# 목표 IK 오차가 이 값보다 크면 도달 불가능 경고 [m].
TARGET_IK_WARN_TOL = 0.03
# True이면 도달 불가능 목표에서 즉시 중단, False이면 경고 후 best-effort 실행.
STOP_ON_UNREACHABLE_TARGET = False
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

# 관절별 토크 크기 비용. 대각값을 키우면 해당 관절 토크 사용을 더 억제한다.
R_TAU_SINGLE = np.diag([5e-4,5e-4,5e-4,6e-4,2.2e-3,2.2e-3,2.2e-3])
R_TAU = np.block([[R_TAU_SINGLE,np.zeros((7,7))],[np.zeros((7,7)),R_TAU_SINGLE]])

def validate_config():
    """구간 폭/분모/계수 설정 오류를 최적화 전에 검출합니다."""
    if not D_SAFE < D_PREF_MIN <= STATIC_PREF_CAP <= D_PREF_MAX <= D_INFLUENCE:
        raise ValueError(
            '거리 설정 순서 오류: D_SAFE < D_PREF_MIN <= STATIC_PREF_CAP '
            '<= D_PREF_MAX <= D_INFLUENCE 이어야 합니다. '
            f'현재 값은 {D_SAFE} < {D_PREF_MIN} <= {STATIC_PREF_CAP} '
            f'<= {D_PREF_MAX} <= {D_INFLUENCE} 입니다.')
    if not V_CLOSE_REFERENCE > 0 or not 0 <= TTC_MIN < TTC_CRITICAL < TTC_NUMERIC_CAP:
        raise ValueError('Invalid speed/TTC normalization')
    if min(M_DISTANCE,M_VELOCITY,M_TTC,W_PREF_FIXED,OBS_WEIGHT,SAFE_VIOLATION_COST_MULT) < 0:
        raise ValueError('Margins and weights must be nonnegative')
    if BETA_RISK_FOR_SMOOTH != 0:
        raise ValueError('이 버전은 위험도-토크 가중치 연결을 제거했습니다.')
    if DEFAULT_SCENARIO not in SCENARIO_CONFIG:
        raise ValueError(f'DEFAULT_SCENARIO {DEFAULT_SCENARIO!r}가 SCENARIO_CONFIG에 없습니다.')
    if DEFAULT_METHOD not in METHOD_CONFIG:
        raise ValueError(f'DEFAULT_METHOD {DEFAULT_METHOD!r}가 METHOD_CONFIG에 없습니다.')
    if DEFAULT_GEOMETRY not in {'surface', 'center'}:
        raise ValueError("DEFAULT_GEOMETRY는 'surface' 또는 'center'여야 합니다.")
    if len(ROBOT_POINT_RADII_M) != 3 or min(ROBOT_POINT_RADII_M) < 0:
        raise ValueError('ROBOT_POINT_RADII_M은 link4/link6/hand의 음이 아닌 반경 3개여야 합니다.')
    if TARGET_IK_WARN_TOL <= 0:
        raise ValueError('TARGET_IK_WARN_TOL은 양수여야 합니다.')
    for scenario_name, values in SCENARIO_CONFIG.items():
        if values['speed_mps'] < 0 or values['radius_m'] < 0 or values['duration_s'] <= 0:
            raise ValueError(f'{scenario_name}: speed/radius는 음이 아니고 duration은 양수여야 합니다.')
    for method_name, values in METHOD_CONFIG.items():
        weights = values['risk_weights_m']
        if len(weights) != 3 or min(weights) < 0:
            raise ValueError(f'{method_name}: risk_weights_m은 음이 아닌 값 3개여야 합니다.')
validate_config()
# Predictor ablation parameters.  M1/M2~M5 mapping remains unchanged unless
# run_step3.py receives an explicit --predictor option.
PREDICTOR_ACCEL_LPF_ALPHA = 0.35
PREDICTOR_MAX_ACCEL_MPS2 = 0.30
PREDICTOR_MAX_SPEED_MPS = 0.50
