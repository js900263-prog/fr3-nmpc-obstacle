# ============================================================
# 논문 시나리오 3 전용 실행 파일
# 시나리오: 협력 모드 + 장애물 회피
# 핵심 목적:
#   높은 협력지수(eta_cop=0.80) 조건에서 한쪽 팔이 장애물을 회피할 때,
#   안전거리 유지와 양팔 협력오차 사이의 trade-off를 확인한다.
# ============================================================

# scenario_3_cooperation_obstacle_reachable_v2.py
# 논문 시나리오 3 전용 파일: cooperation-dominant obstacle avoidance
# Put at: NMPCC_OBS/simulation/시나리오3_협력모드_장애물회피_가까운목표_v2_FULL.py

import os
import time
from collections import Counter
import numpy as np
import casadi as ca
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

# ============================================================
# 0. USER PARAMETERS - 여기만 우선 바꿔가며 실험하면 됩니다
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_robotic_arm_dir(start_dir):
    """
    Locate the RoboticArm project root robustly.

    This file may be placed at one of these paths:
      1) RoboticArm/NMPCC_OBS/
      2) RoboticArm/NMPCC_OBS/simulation/
      3) RoboticArm/NMPCC_OBS/FINAL_Simulation_Files/
      4) RoboticArm/

    The previous fixed expression `../..` failed when the script was placed
    directly in `RoboticArm/NMPCC_OBS`, because it produced
    `.../VSstudio_codeFiles/NMPCC_OBS/...` instead of
    `.../VSstudio_codeFiles/RoboticArm/NMPCC_OBS/...`.
    """
    d = os.path.abspath(start_dir)
    for _ in range(8):
        # Case: d is the project root, e.g. .../RoboticArm
        if os.path.isdir(os.path.join(d, "NMPCC_OBS", "assets")):
            return d

        # Case: d is the NMPCC_OBS directory itself
        if os.path.basename(d) == "NMPCC_OBS" and os.path.isdir(os.path.join(d, "assets")):
            return os.path.dirname(d)

        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent

    # Safe fallback for the common layout RoboticArm/NMPCC_OBS/<this file or subfolder>
    if os.path.basename(os.path.abspath(start_dir)) == "NMPCC_OBS":
        return os.path.dirname(os.path.abspath(start_dir))
    return os.path.abspath(os.path.join(start_dir, "..", ".."))


ROBOTIC_ARM_DIR = _find_robotic_arm_dir(CURRENT_DIR)

# [XML] 같은 방향/parallel dual Panda XML을 사용합니다.
# 먼저 NMPCC_OBS/tools/make_dual_panda_mirror_xml.py를 실행해서
# dual_panda_same_direction_torque.xml이 생성되어 있어야 합니다.
DUAL_XML = os.path.join(ROBOTIC_ARM_DIR, "NMPCC_OBS", "assets", "dual_panda_same_direction_torque.xml")
SCRIPT_VERSION_NAME = "scenario_3_cooperation_obstacle_reachable_v2_full"
PLOT_DIR_NAME = os.path.join("My_simulation_results", "논문_시나리오별", "시나리오3_협력모드_장애물회피_가까운목표_v2_FULL")

# ############################################################
# [A] SIMULATION / VIEWER SETTINGS
# ############################################################
MAX_SIM_TIME = 8.0                  # 전체 시뮬레이션 시간 [s]
VIEWER_START_DELAY_SECONDS = 4.0    # viewer가 열린 뒤 몇 초 정지해서 시작/목표/장애물 확인할지
REALTIME_SLEEP = 0.001
PRINT_EVERY = 50
SOLVE_EVERY = 8                     # 몇 MuJoCo step마다 MPC를 다시 풀지
RUN_VIEWER = True
PLOT_AFTER_SIM = True
SAVE_PLOTS = True


# ############################################################
# [PAPER-FEEDBACK MODE]
# 교수님 피드백 반영:
#   - 시나리오 3, 2, 1 순서로 자동 실행
#   - 각 시나리오마다 기존 NMPCC baseline(장애물 cost OFF)을 얇은 점선으로 overlay
#   - 논문용 그림은 3D trajectory와 obstacle-distance plot만 저장
#   - safe/influence/preferred zone 침범 정도를 정량 table(csv/md)로 저장
# ############################################################
PAPER_FEEDBACK_BATCH_MODE = True
PAPER_SCENARIO_RUN_ORDER = ["P4_COOP_SYNC_OBS", "P3_PROPOSED_BOX_OBS", "P2_PROPOSED_HUMAN_OBS"]
PAPER_SCENARIO_DISPLAY_NAMES = {
    "P4_COOP_SYNC_OBS": "Scenario 3: cooperation-dominant obstacle avoidance",
    "P3_PROPOSED_BOX_OBS": "Scenario 2: box / low-risk obstacle",
    "P2_PROPOSED_HUMAN_OBS": "Scenario 1: human / high-risk obstacle",
}
PAPER_COMPARISON_ROOT = os.path.join(
    "My_simulation_results",
    "논문_최종비교_시나리오3_2_1_baseline_overlay"
)
# 논문용 figure만 만들 때는 viewer를 끄는 것이 빠릅니다. 실제 움직임을 보고 싶으면 True로 바꾸세요.
RUN_VIEWER_IN_BATCH = False
# baseline은 기존 논문 방식에 맞게 obstacle avoidance cost/index만 끕니다.
BASELINE_WITHOUT_OBSTACLE_COST_LABEL = "Baseline NMPCC (without obstacle index)"
PROPOSED_WITH_OBSTACLE_COST_LABEL = "Proposed NMPCC (with obstacle index)"

# ############################################################
# [B] DUAL ROBOT BASE SETTINGS
# ############################################################
# 같은 방향 배치 기준: 왼팔은 y=-0.38, 오른팔은 y=+0.38 근처에 배치됩니다.
# 이 값은 XML 생성기의 BASE_SEPARATION_Y와 맞아야 합니다.
BASE_SEPARATION_Y = 0.76
LEFT_BASE_POS = np.array([0.0, -BASE_SEPARATION_Y / 2.0, 0.0])
RIGHT_BASE_POS = np.array([0.0, BASE_SEPARATION_Y / 2.0, 0.0])

# ############################################################
# [논문 시나리오 3 v2]
# 기존 시나리오 3에서는 목표점 x가 너무 멀어 목표 수렴이 어려웠습니다.
# 이 버전은 시작점/목표점/장애물을 모두 베이스 쪽으로 당겨,
# 목표점 수렴 + 장애물 회피 + 협력오차 회복을 동시에 확인하기 위한 논문용 geometry입니다.
# ############################################################

# ############################################################
# [C] START POINT SETTINGS - 시작점 변경 위치
# ############################################################
# START_POINT_MODE = "home_joint"      : 아래 Q_HOME_LEFT/RIGHT 관절각에서 시작
# START_POINT_MODE = "manual_ee_xyz"   : 아래 LEFT_START_WORLD / RIGHT_START_WORLD 위치로 EE tip을 IK로 맞춘 뒤 시작
#
# 추천: 두 팔의 이동 경로가 동시에 장애물을 지나가게 보려면 manual_ee_xyz 사용.
START_POINT_MODE = "manual_ee_xyz"

# 관절각 시작값. manual_ee_xyz에서도 IK 초기 guess로 사용됩니다.
Q_HOME_LEFT = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=float)
Q_HOME_RIGHT = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=float)

# [중요] 월드 좌표계 기준 EE tip 시작점 [x, y, z] [m]
# 왼팔/오른팔이 양쪽에서 출발해 중앙 장애물을 함께 지나가도록 배치한 예시입니다.
LEFT_START_WORLD = np.array([0.32, -0.32, 0.52], dtype=float)
RIGHT_START_WORLD = np.array([0.14,  0.30, 0.52], dtype=float)

# IK 설정. final_err가 너무 크면 시작점이 로봇 작업공간 밖이거나 관절 제한에 걸린 것입니다.
START_IK_MAX_ITER = 250
START_IK_TOL = 0.004          # 4 mm 이내면 성공으로 판단
START_IK_DAMPING = 0.045      # 커질수록 안정적, 작을수록 빠르지만 튈 수 있음
START_IK_STEP_SCALE = 0.75

GRIPPER_OPEN_Q = 0.04
GRIPPER_CTRL = 255.0

# ############################################################
# [D] TARGET / REFERENCE POINT SETTINGS - 목표점 변경 위치
# ############################################################
# TASK_POINT_MODE = "manual_world"       : LEFT_REF_WORLD / RIGHT_REF_WORLD를 그대로 목표점으로 사용
# TASK_POINT_MODE = "offset_from_initial": 시작점 기준 offset을 더해 목표점 생성
TASK_POINT_MODE = "manual_world"

# [중요] 월드 좌표계 기준 EE tip 목표점 [x, y, z] [m]
# 아래 예시는 두 팔이 동시에 중앙 방향으로 이동하여 obstacle influence zone에 걸리게 만든 배치입니다.
LEFT_REF_WORLD = np.array([0.35,  0.11, 0.505], dtype=float)
RIGHT_REF_WORLD = np.array([0.35,  0.09, 0.505], dtype=float)

# offset 모드를 쓸 때만 사용됩니다.
LEFT_REF_OFFSET_FROM_INIT = np.array([0.16, 0.16, -0.015], dtype=float)
RIGHT_REF_OFFSET_FROM_INIT = np.array([0.16, -0.46, -0.015], dtype=float)

# ############################################################
# [E] OBSTACLE SETTINGS - 장애물 위치/크기 변경 위치
# ############################################################
# OBSTACLE_MODE = "manual_world"    : OBSTACLE_WORLD를 그대로 장애물 중심으로 사용
# OBSTACLE_MODE = "between_targets" : 두 목표점 중간에 장애물 배치 + OBSTACLE_LATERAL_OFFSET 적용
OBSTACLE_MODE = "manual_world"

# [중요] 월드 좌표계 기준 장애물 중심 [x, y, z] [m]
# 두 팔의 경로가 동시에 걸리도록 left/right target 사이 중앙 근처에 둔 예시입니다.
OBSTACLE_WORLD = np.array( [0.48, -0.90, 0.512], dtype=float)
OBSTACLE_LATERAL_OFFSET = np.array([0.0, 0.0, 0.0], dtype=float)

# 장애물 크기/안전거리.
# D_SAFE      : viewer의 빨간 구 반지름 + MPC 안전거리. 커질수록 더 크게 피합니다.
# D_INFLUENCE : viewer의 주황 투명 구 반지름. 커질수록 더 멀리서부터 회피합니다.
# OBS_WEIGHT  : 장애물 회피 비용 가중치. 커질수록 목표 추종보다 회피를 우선합니다.
USE_OBSTACLE_COST = True
USE_HARD_SAFETY_CONSTRAINT = False   # True는 솔버 실패 가능성이 커서 일단 False 추천
D_SAFE = 0.065
# D_INFLUENCE는 obstacle influence zone의 반지름입니다.
# 이 값 하나를 바꾸면 MPC cost, viewer marker, trajectory plot, distance plot, preferred clearance 상한이 모두 같이 바뀝니다.
D_INFLUENCE = 0.210
OBS_WEIGHT = 82000.0
INFLUENCE_COST_MULT = 0.22
SAFE_VIOLATION_COST_MULT = 160.0

# ############################################################
# [E-NEW] PREFERRED-CLEARANCE RISK-AWARE OBSTACLE SETTINGS
# ############################################################
# 최종 논문 아이디어의 핵심:
#   기존 논문 효과(eta_cop, eta_f로 tracking/synchronization/force mode 전환)는 유지합니다.
#   추가로 장애물 종류 rho_obs에 따라 "피해야 하는 선호 거리" D_pref를 바꿉니다.
#
# 왜 단순 w_obs가 아니라 D_pref인가?
#   w_obs만 바꾸면 숫자는 변하지만 실제 경로 차이가 작을 수 있습니다.
#   D_pref를 바꾸면 사람 장애물은 더 멀리서부터 비용이 생기고,
#   박스 장애물은 D_safe만 지키며 더 가까이 지나갈 수 있어 차이가 시각적으로 잘 보입니다.
#
#   D_pref = clip(D_safe + m0 + m_rho*rho_obs + m_force*eta_f*rho_obs,
#                 D_PREF_MIN, D_PREF_MAX)
#
#   eta_pref = clip((D_pref - d_min)/(D_pref - D_safe), 0, 1)
#   J_obs = OBS_WEIGHT * [ C_safe*J_safe + w_pref*J_pref ]
#
# METHOD = "PROPOSED"      : 새 preferred-clearance 방식
# METHOD = "BASELINE_FIXED": 기존 fixed influence 방식
METHOD = "PROPOSED"

# 장애물 종류 위험도 rho_obs: 박스 0.2, 깨지기 쉬운 물체 0.6, 사람 1.0 추천
RHO_OBS = 0.6

# 들고 있는 물체 민감도 rho_obj: 딱딱한 물체 0.2, 보통 0.5, 부드러운/깨지기 쉬운 물체 1.0
# rho_obj는 장애물 거리가 아니라 협력 안정성, 힘 안정성, 토크 부드러움에 반영됩니다.
RHO_OBJ = 0.7

# 장애물 종류에 따라 선호 회피거리 D_pref를 만드는 파라미터
# AUTO_SYNC_OBSTACLE_ZONE_PARAMS=True이면 D_SAFE/D_INFLUENCE를 바꿨을 때
# D_PREF_MIN/D_PREF_MAX도 자동으로 안전한 범위로 맞춰집니다.
AUTO_SYNC_OBSTACLE_ZONE_PARAMS = True
D_PREF_MIN_MARGIN = 0.035
D_PREF_MIN = None               # 자동 계산: D_SAFE + D_PREF_MIN_MARGIN
D_PREF_MAX = None               # 자동 계산: D_INFLUENCE
D_PREF_BASE_MARGIN = 0.035      # 모든 장애물에 대한 기본 여유거리
D_PREF_RHO_MARGIN = 0.145       # 사람/고위험 장애물일수록 더 멀리서 회피
D_PREF_FORCE_MARGIN = 0.030     # force safety 상황에서 고위험 장애물 회피거리 추가

# preferred zone cost의 가중치. 핵심 차이는 D_pref가 만들고, 이 가중치는 보조 역할입니다.
W_PREF_BASE = 0.55
W_PREF_RHO = 0.55
W_PREF_COP_RELIEF = 0.20        # 저위험 장애물에서 협력 우선일 때 회피 완화
W_PREF_MIN = 0.20
W_PREF_MAX = 1.60

# ############################################################
# [E-NEW-2] OBJECT STABILITY / FORCE-SMOOTHNESS SETTINGS
# ############################################################
# 2단계: 상대위치/상대속도 협력 안정성 cost
#   J_obj_coop = W_REL*(1+A_REL*eta_cop)*(1+A_OBJ*rho_obj)||e_rel||^2
#              + W_VREL*(1+A_VREL*eta_cop)*(1+A_OBJ*rho_obj)||edot_rel||^2
# 의미: 물체를 들고 갈 때는 장애물 회피뿐 아니라 두 팔 사이 거리/속도 차이가 물체 안정성에 직접적입니다.
USE_RELATIVE_OBJECT_STABILITY_COST = True
W_REL = 260.0
A_REL = 2.0
W_VREL = 14.0
A_VREL = 2.0
A_OBJ_STABILITY = 2.0

# 3단계: 힘지수 기반 토크 변화량 smooth cost
#   J_smooth_force = W_DTAU*(1+A_TAU*eta_f)*(1+A_OBJ_TAU*rho_obj)||tau_k - tau_{k-1}||^2
# 의미: 힘/물체 안정성이 중요할수록 급격한 회피 토크를 억제합니다.
USE_FORCE_SMOOTH_TORQUE_DELTA_COST = True
W_DTAU = 0.0022
A_TAU = 4.0
A_OBJ_TAU = 2.0
BETA_RISK_FOR_SMOOTH = 1.2

# 4단계: 힘 변화량 및 힘 유지 안정성 cost
#   J_force_stable = W_FORCE*(1+A_FORCE_STABLE*eta_f)||f-f_ref||^2
#                  + W_DFORCE*(1+A_FORCE_STABLE*eta_f)*(1+A_OBJ*rho_obj)||Delta f||^2
# 의미: eta_f가 커질수록 접촉힘/내부힘이 목표값 근처에서 부드럽게 유지되도록 합니다.
USE_FORCE_STABILITY_COST = True
W_FORCE_STABLE = 0.14
W_DFORCE = 0.055
A_FORCE_STABLE = 4.0

# ############################################################
# [F] FORCE / COOPERATION MODE SETTINGS
# ############################################################
# 환경힘 위치는 기본적으로 ref와 같게 둡니다.
# 힘 실험을 강하게 보고 싶으면 LEFT_ENV_OFFSET_FROM_REF 등을 조금 바꿔도 됩니다.
LEFT_ENV_OFFSET_FROM_REF = np.zeros(3)
RIGHT_ENV_OFFSET_FROM_REF = np.zeros(3)
# Smooth mode schedule: tracking -> cooperation -> force/impedance
T_TRACK_END = 0.0
T_COOP_END = 8.0
ETA_RAMP_TIME = 0.10
ETA_COP_TRACK, ETA_F_TRACK = 0.35, 0.0
ETA_COP_COOP, ETA_F_COOP = 0.35, 0.0
ETA_COP_FORCE, ETA_F_FORCE = 0.35, 0.0
FORCE_SCALE_N = 15.0
USE_ENV_FORCE_IN_MPC = True
USE_ENV_FORCE_IN_PLANT = True
K_ENV = np.diag([80.0, 80.0, 80.0])
F_REF_LEFT = np.zeros(3)
F_REF_RIGHT = np.zeros(3)

# MPC settings
MPC_N = 7
MPC_DT = 0.050
IPOPT_MAX_ITER = 180
IPOPT_TOL = 1e-4
W_E = 900.0
W_EDOT = 18.0
W_QDOT = 4.0
W_TERMINAL = 12.0
R_TAU_SINGLE = np.diag([5e-4, 5e-4, 5e-4, 6e-4, 2.2e-3, 2.2e-3, 2.2e-3])
R_TAU = np.block([[R_TAU_SINGLE, np.zeros((7, 7))], [np.zeros((7, 7)), R_TAU_SINGLE]])

TAU_LIMIT_SINGLE = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
TAU_LIMIT = np.r_[TAU_LIMIT_SINGLE, TAU_LIMIT_SINGLE]
Q_MIN_SINGLE = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX_SINGLE = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
QDOT_MAX_SINGLE = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5])
EE_LOCAL_OFFSET_IN_HAND = np.array([0.0, 0.0, 0.1034])


# ============================================================
# 0-EXPERIMENT. SCENARIO PRESET CENTER
# ============================================================
# 사용법:
#   1) 아래 EXPERIMENT_PRESET 이름만 바꾸면 실험 조건이 한 번에 바뀝니다.
#   2) 직접 손으로 튜닝하고 싶으면 APPLY_EXPERIMENT_PRESET = False 로 두고,
#      위 [C]~[F] 파라미터를 직접 수정하면 됩니다.
#   3) 모든 시나리오는 "단일 장애물" 기준입니다. 장애물 2개 통로 실험은 별도 다중 장애물 버전이 필요합니다.
#
# 핵심 수식 요약:
#   eta_obs_i = clip((D_INFLUENCE - d_obs_i) / (D_INFLUENCE - D_SAFE), 0, 1)
#   lambda_risk_i = RHO_OBS * eta_obs_i
#   w_inf_i = clip(WOBS_BASE + A_RISK*lambda_risk_i
#                  - A_COP_GATE*(1-lambda_risk_i)*eta_cop,
#                  WOBS_MIN, WOBS_MAX)
#
#   J_obj_coop = W_REL*(1+A_REL*eta_cop)||e_rel||^2
#              + W_VREL*(1+A_VREL*eta_cop)||edot_rel||^2
#
#   J_smooth_force = W_DTAU*(1+A_TAU*eta_f)*(1+BETA_RISK_FOR_SMOOTH*lambda_risk_global)
#                    ||tau_k - tau_{k-1}||^2
#
#   J_force_stable = W_FORCE_STABLE*(1+A_FORCE_STABLE*eta_f)||f-f_ref||^2
#                  + W_DFORCE*(1+A_FORCE_STABLE*eta_f)||Delta f||^2
#
# 시나리오 이름 추천 순서:
#   S00_BASELINE_FIXED_OBS                : 기존 방식 baseline 비교
#   S01_BOX_HARD_OBJECT_COOP_PRIORITY     : 낮은 위험 장애물 + 딱딱한 물체 + 협력 우선
#   S02_HUMAN_HARD_OBJECT_SAFETY_PRIORITY : 사람 장애물 + 딱딱한 물체 + 안전 우선
#   S03_BOX_SOFT_OBJECT_FORCE_STABILITY   : 낮은 위험 장애물 + 부드러운 물체 + 힘 안정성 확인
#   S04_HUMAN_SOFT_OBJECT_MAIN_PAPER      : 사람 장애물 + 부드러운 물체, 논문 메인 추천
#   S05_ONE_ARM_OBSTACLE_COOP_TRADEOFF    : 한쪽 팔만 장애물 영향, 협력 trade-off 확인
#   S06_CLOSE_OBSTACLE_RISK_STRESS        : 장애물 가까운 stress test
#   S07_FORCE_SMOOTHNESS_ABLATION         : 힘/토크 smoothness 효과 확인
#   S08_OBSTACLE_DISTANCE_PERFORMANCE     : 회피 거리 성능 확인용 배치
APPLY_EXPERIMENT_PRESET = False
EXPERIMENT_PRESET = "MANUAL_FIXED_USER_GEOMETRY"

EXPERIMENT_SCENARIOS = {
    # ------------------------------------------------------------
    # S00. 기존 방식 baseline
    # 목적: 새 아이디어를 끈 상태와 켠 상태를 비교하기 위한 기준 실험.
    # 기대: risk_gate/w_inf/object stability/force stability 그래프가 거의 의미 없거나 OFF.
    # ------------------------------------------------------------
    "S00_BASELINE_FIXED_OBS": {
        "_description": "기존 고정 장애물 cost baseline. 새 아이디어 OFF.",
        "LEFT_START_WORLD": np.array([0.40, -0.10, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.40,  0.35, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.72,  0.18, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.72,  0.47, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.55, 0.03, 0.512], dtype=float),
        "D_SAFE": 0.075,
        "D_INFLUENCE": 0.220,
        "OBS_WEIGHT": 90000.0,
        "RHO_OBS": 0.6,
        "USE_RISK_GATED_OBS_WEIGHT": False,
        "USE_RELATIVE_OBJECT_STABILITY_COST": False,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,
        "USE_FORCE_STABILITY_COST": False,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.1,
        "ETA_COP_TRACK": 0.35, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.35, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.35, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
    },

    # ------------------------------------------------------------
    # S01. 박스 장애물 + 딱딱한 물체 + 협력 우선
    # 목적: rho_obs가 낮으면 협력 유지 때문에 influence 회피가 조금 완만해지는지 확인.
    # 기대: e_rel, edot_rel이 작아지고, w_inf가 사람 장애물보다 낮음.
    # ------------------------------------------------------------
    "S01_BOX_HARD_OBJECT_COOP_PRIORITY": {
        "_description": "낮은 위험 장애물(박스) + 딱딱한 물체 운반. 협력 우선.",
        "LEFT_START_WORLD": np.array([0.42, -0.22, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.42,  0.22, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.76, -0.02, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.76,  0.22, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.59, 0.06, 0.512], dtype=float),
        "D_SAFE": 0.070,
        "D_INFLUENCE": 0.215,
        "OBS_WEIGHT": 85000.0,
        "RHO_OBS": 0.2,
        "WOBS_BASE": 0.12,
        "A_RISK": 0.90,
        "A_COP_GATE": 0.55,
        "WOBS_MIN": 0.03,
        "WOBS_MAX": 1.60,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,
        "USE_FORCE_STABILITY_COST": False,
        "W_REL": 500.0,
        "A_REL": 2.5,
        "W_VREL": 25.0,
        "A_VREL": 2.5,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.1,
        "ETA_COP_TRACK": 0.75, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.75, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.75, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
    },

    # ------------------------------------------------------------
    # S02. 사람 장애물 + 딱딱한 물체 + 안전 우선
    # 목적: rho_obs=1일 때 협력 때문에 회피가 약해지지 않는지 확인.
    # 기대: lambda_risk와 w_inf가 S01보다 커지고, min obstacle distance 증가.
    # ------------------------------------------------------------
    "S02_HUMAN_HARD_OBJECT_SAFETY_PRIORITY": {
        "_description": "사람/고위험 장애물 + 딱딱한 물체. 안전 우선.",
        "LEFT_START_WORLD": np.array([0.42, -0.22, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.42,  0.22, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.76, -0.02, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.76,  0.22, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.59, 0.06, 0.512], dtype=float),
        "D_SAFE": 0.080,
        "D_INFLUENCE": 0.235,
        "OBS_WEIGHT": 105000.0,
        "RHO_OBS": 1.0,
        "WOBS_BASE": 0.15,
        "A_RISK": 1.25,
        "A_COP_GATE": 0.45,
        "WOBS_MIN": 0.05,
        "WOBS_MAX": 2.20,
        "SAFE_VIOLATION_COST_MULT": 170.0,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,
        "USE_FORCE_STABILITY_COST": False,
        "W_REL": 450.0,
        "A_REL": 2.0,
        "W_VREL": 22.0,
        "A_VREL": 2.0,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.1,
        "ETA_COP_TRACK": 0.65, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.65, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.65, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
    },

    # ------------------------------------------------------------
    # S03. 박스 장애물 + 부드러운 물체 + 힘 안정성
    # 목적: 장애물은 낮은 위험이므로, 물체를 안정적으로 잡는 힘/상대거리/토크 변화가 중요.
    # 기대: force_delta, tau_delta, rel_vel_err가 작아지는지 확인.
    # ------------------------------------------------------------
    "S03_BOX_SOFT_OBJECT_FORCE_STABILITY": {
        "_description": "낮은 위험 장애물 + 부드러운 물체. 힘 유지/부드러움 우선.",
        "LEFT_START_WORLD": np.array([0.42, -0.24, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.42,  0.24, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.76, -0.04, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.76,  0.24, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.58, 0.08, 0.512], dtype=float),
        "D_SAFE": 0.070,
        "D_INFLUENCE": 0.220,
        "OBS_WEIGHT": 85000.0,
        "RHO_OBS": 0.2,
        "WOBS_BASE": 0.12,
        "A_RISK": 0.85,
        "A_COP_GATE": 0.55,
        "WOBS_MIN": 0.03,
        "WOBS_MAX": 1.70,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": True,
        "USE_FORCE_STABILITY_COST": True,
        "W_REL": 520.0,
        "A_REL": 2.5,
        "W_VREL": 32.0,
        "A_VREL": 2.5,
        "W_DTAU": 0.0040,
        "A_TAU": 5.0,
        "BETA_RISK_FOR_SMOOTH": 1.5,
        "W_FORCE_STABLE": 0.35,
        "W_DFORCE": 0.12,
        "A_FORCE_STABLE": 5.0,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 0.6,
        "ETA_RAMP_TIME": 0.12,
        "ETA_COP_TRACK": 0.55, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.65, "ETA_F_COOP": 0.25,
        "ETA_COP_FORCE": 0.60, "ETA_F_FORCE": 0.75,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.035, 0.00]),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.035, 0.00]),
        "K_ENV": np.diag([80.0, 80.0, 80.0]),
    },

    # ------------------------------------------------------------
    # S04. 논문 메인 추천: 사람 장애물 + 부드러운 물체
    # 목적: risk-gated obstacle avoidance + cooperative object stability + force smoothness 전체 확인.
    # 기대: 사람 장애물에서는 w_inf와 lambda_risk가 커짐. 동시에 rel_err/force_delta/tau_delta가 부드러워짐.
    # ------------------------------------------------------------
    "S04_HUMAN_SOFT_OBJECT_MAIN_PAPER": {
        "_description": "논문 메인 추천. 사람 장애물 + 부드러운 물체 운반.",
        "LEFT_START_WORLD": np.array([0.42, -0.24, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.42,  0.24, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.76, -0.04, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.76,  0.24, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.58, 0.08, 0.512], dtype=float),
        "D_SAFE": 0.080,
        "D_INFLUENCE": 0.240,
        "OBS_WEIGHT": 105000.0,
        "RHO_OBS": 1.0,
        "WOBS_BASE": 0.16,
        "A_RISK": 1.25,
        "A_COP_GATE": 0.45,
        "WOBS_MIN": 0.05,
        "WOBS_MAX": 2.30,
        "SAFE_VIOLATION_COST_MULT": 190.0,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": True,
        "USE_FORCE_STABILITY_COST": True,
        "W_REL": 520.0,
        "A_REL": 2.5,
        "W_VREL": 35.0,
        "A_VREL": 2.5,
        "W_DTAU": 0.0045,
        "A_TAU": 5.0,
        "BETA_RISK_FOR_SMOOTH": 2.5,
        "W_FORCE_STABLE": 0.38,
        "W_DFORCE": 0.14,
        "A_FORCE_STABLE": 5.0,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 0.6,
        "ETA_RAMP_TIME": 0.12,
        "ETA_COP_TRACK": 0.50, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.65, "ETA_F_COOP": 0.25,
        "ETA_COP_FORCE": 0.60, "ETA_F_FORCE": 0.75,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.035, 0.00]),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.035, 0.00]),
        "K_ENV": np.diag([80.0, 80.0, 80.0]),
    },

    # ------------------------------------------------------------
    # S05. 한쪽 팔만 장애물 영향: 협력 trade-off 확인
    # 목적: 왼팔만 장애물 영향권에 걸릴 때, 오른팔이 상대거리 유지를 위해 같이 움직이는지 확인.
    # 기대: eta_cop가 클수록 e_rel 작고, 오른팔 궤적도 반응함.
    # ------------------------------------------------------------
    "S05_ONE_ARM_OBSTACLE_COOP_TRADEOFF": {
        "_description": "한쪽 팔만 장애물 영향. 협력 지수 효과 확인.",
        "LEFT_START_WORLD": np.array([0.40, -0.10, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.40,  0.35, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.72,  0.18, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.72,  0.47, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.55, 0.03, 0.512], dtype=float),
        "D_SAFE": 0.075,
        "D_INFLUENCE": 0.220,
        "OBS_WEIGHT": 90000.0,
        "RHO_OBS": 0.6,
        "WOBS_BASE": 0.14,
        "A_RISK": 1.0,
        "A_COP_GATE": 0.50,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,
        "USE_FORCE_STABILITY_COST": False,
        "W_REL": 600.0,
        "A_REL": 3.0,
        "W_VREL": 28.0,
        "A_VREL": 2.5,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.1,
        "ETA_COP_TRACK": 0.80, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.80, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.80, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
    },

    # ------------------------------------------------------------
    # S06. 가까운 장애물 stress test
    # 목적: safe/influence 반경, OBS_WEIGHT, risk gate가 회피 성능을 실제로 올리는지 확인.
    # 주의: 너무 가까우면 solver가 실패하거나 목표 추종을 크게 포기할 수 있음.
    # ------------------------------------------------------------
    "S06_CLOSE_OBSTACLE_RISK_STRESS": {
        "_description": "가까운 장애물 stress test. 회피 성능/안전거리 확인.",
        "LEFT_START_WORLD": np.array([0.50, -0.26, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.50,  0.26, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.75, -0.04, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.75,  0.04, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.61, 0.00, 0.512], dtype=float),
        "D_SAFE": 0.085,
        "D_INFLUENCE": 0.250,
        "OBS_WEIGHT": 125000.0,
        "RHO_OBS": 1.0,
        "WOBS_BASE": 0.18,
        "A_RISK": 1.40,
        "A_COP_GATE": 0.30,
        "WOBS_MIN": 0.05,
        "WOBS_MAX": 2.60,
        "SAFE_VIOLATION_COST_MULT": 220.0,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": True,
        "USE_FORCE_STABILITY_COST": True,
        "W_REL": 420.0,
        "A_REL": 2.0,
        "W_VREL": 24.0,
        "A_VREL": 2.0,
        "W_DTAU": 0.0050,
        "A_TAU": 5.0,
        "BETA_RISK_FOR_SMOOTH": 2.5,
        "W_FORCE_STABLE": 0.30,
        "W_DFORCE": 0.10,
        "A_FORCE_STABLE": 4.0,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 0.8,
        "ETA_RAMP_TIME": 0.15,
        "ETA_COP_TRACK": 0.45, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.60, "ETA_F_COOP": 0.2,
        "ETA_COP_FORCE": 0.55, "ETA_F_FORCE": 0.65,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.030, 0.00]),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.030, 0.00]),
    },

    # ------------------------------------------------------------
    # S07. 힘/토크 smoothness ablation용
    # 목적: 같은 배치에서 USE_FORCE_SMOOTH_TORQUE_DELTA_COST, USE_FORCE_STABILITY_COST를 True/False로 바꿔 비교.
    # 기대: True일 때 tau_delta, force_delta가 감소.
    # ------------------------------------------------------------
    "S07_FORCE_SMOOTHNESS_ABLATION": {
        "_description": "힘/토크 smoothness 효과 확인. ON/OFF 비교용.",
        "LEFT_START_WORLD": np.array([0.42, -0.20, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.42,  0.20, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.76,  0.02, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.76,  0.30, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.60, 0.10, 0.512], dtype=float),
        "D_SAFE": 0.075,
        "D_INFLUENCE": 0.225,
        "OBS_WEIGHT": 95000.0,
        "RHO_OBS": 0.6,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": True,
        "USE_FORCE_STABILITY_COST": True,
        "W_REL": 420.0,
        "A_REL": 2.0,
        "W_VREL": 28.0,
        "A_VREL": 2.0,
        "W_DTAU": 0.0060,
        "A_TAU": 6.0,
        "BETA_RISK_FOR_SMOOTH": 2.0,
        "W_FORCE_STABLE": 0.45,
        "W_DFORCE": 0.16,
        "A_FORCE_STABLE": 6.0,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 0.5,
        "ETA_RAMP_TIME": 0.1,
        "ETA_COP_TRACK": 0.35, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.45, "ETA_F_COOP": 0.25,
        "ETA_COP_FORCE": 0.45, "ETA_F_FORCE": 0.85,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.045, 0.00]),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.045, 0.00]),
    },

    # ------------------------------------------------------------
    # S08. 장애물 회피 성능 변화 확인용
    # 목적: D_SAFE, D_INFLUENCE, OBS_WEIGHT, RHO_OBS 변화가 min distance에 주는 영향 확인.
    # 기대: D_INFLUENCE/OBS_WEIGHT/RHO_OBS 증가 시 더 빨리, 더 크게 회피.
    # ------------------------------------------------------------
    "S08_OBSTACLE_DISTANCE_PERFORMANCE": {
        "_description": "장애물 회피 성능 변화 확인. min obstacle distance 분석용.",
        "LEFT_START_WORLD": np.array([0.52, -0.28, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.52,  0.28, 0.52], dtype=float),
        "LEFT_REF_WORLD": np.array([0.73, -0.07, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.73,  0.07, 0.505], dtype=float),
        "OBSTACLE_WORLD": np.array([0.625, 0.00, 0.512], dtype=float),
        "D_SAFE": 0.075,
        "D_INFLUENCE": 0.230,
        "OBS_WEIGHT": 110000.0,
        "RHO_OBS": 0.8,
        "WOBS_BASE": 0.15,
        "A_RISK": 1.20,
        "A_COP_GATE": 0.35,
        "WOBS_MIN": 0.05,
        "WOBS_MAX": 2.30,
        "USE_RISK_GATED_OBS_WEIGHT": True,
        "USE_RELATIVE_OBJECT_STABILITY_COST": False,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,
        "USE_FORCE_STABILITY_COST": False,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.1,
        "ETA_COP_TRACK": 0.20, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.20, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.20, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
    },
}


def apply_experiment_preset(name):
    """Apply a scenario preset by writing values into global parameters.

    이 함수는 실험 시나리오 딕셔너리의 값을 전역 파라미터에 덮어씁니다.
    즉, solver가 만들어지기 전에 EXPERIMENT_PRESET 하나만 바꿔서 실험 조건을 바꿀 수 있습니다.
    """
    global SCRIPT_VERSION_NAME, PLOT_DIR_NAME
    if not APPLY_EXPERIMENT_PRESET:
        print("[Scenario] APPLY_EXPERIMENT_PRESET=False. Manual parameters are used.")
        return
    if name not in EXPERIMENT_SCENARIOS:
        raise ValueError(f"Unknown EXPERIMENT_PRESET: {name}. Available: {list(EXPERIMENT_SCENARIOS.keys())}")
    cfg = EXPERIMENT_SCENARIOS[name]
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        globals()[key] = value
    SCRIPT_VERSION_NAME = f"v3_{name}"
    PLOT_DIR_NAME = f"sim_results_v3_{name}"
    print("\n========== Experiment Preset Applied ==========")
    print("Preset:", name)
    print("Description:", cfg.get("_description", ""))
    print("Results folder:", PLOT_DIR_NAME)
    print("===============================================\n")


apply_experiment_preset(EXPERIMENT_PRESET)


# ============================================================
# 0-PAPER. PAPER-READY SCENARIO CENTER
# ============================================================
# 논문용 실험은 아래 PAPER_SCENARIO 한 줄만 바꿔서 실행합니다.
# 기존 논문 효과(협력/힘 지수)와 제안 장애물 회피 효과를 분리해서 보기 위한 구성입니다.
#
# 추천 실행 순서:
#   P0_ORIGINAL_NO_OBS      : 기존 논문 방식에 가까운 상태. 장애물 회피 cost OFF.
#   P1_FIXED_OBS_BASELINE   : 기존 NMPCC + 고정 장애물 cost.
#   P2_PROPOSED_HUMAN_OBS   : 제안 방식, 사람/고위험 장애물.
#   P3_PROPOSED_BOX_OBS     : 제안 방식, 박스/저위험 장애물.
#   P4_COOP_SYNC_OBS        : 협력/동기화 모드에서 장애물 회피와 협력오차 trade-off 확인.
#   P5_FORCE_INDEX_OFF      : force index OFF. r_ref를 따라가므로 f=0이 되지 않는 비교군.
#   P6_FORCE_INDEX_ON       : force index ON. r_env 방향으로 움직이며 force가 0에 가까워지는지 확인.
#   P7_SOFT_OBJECT_FULL     : 사람 장애물 + 부드러운 물체 운반, 최종 종합 시나리오.
APPLY_PAPER_SCENARIO = True
# 지금부터는 장애물 회피 논문 실험 단계입니다.
# 아래 PAPER_SCENARIO 한 줄만 바꾸면서 실행하세요.
# 1) P1_FIXED_OBS_BASELINE  : fixed obstacle baseline
# 2) P2_PROPOSED_HUMAN_OBS  : proposed, human/high-risk obstacle
# 3) P3_PROPOSED_BOX_OBS    : proposed, box/low-risk obstacle
# 4) P4_COOP_SYNC_OBS       : cooperation + obstacle trade-off
# 5) P7_SOFT_OBJECT_FULL    : integrated final scenario
PAPER_SCENARIO = "P4_COOP_SYNC_OBS"

COMMON_PAPER_GEOMETRY = {
    "START_POINT_MODE": "manual_ee_xyz",
    "TASK_POINT_MODE": "manual_world",
    "OBSTACLE_MODE": "manual_world",
    "LEFT_START_WORLD": np.array([0.22, -0.28, 0.52], dtype=float),
    "RIGHT_START_WORLD": np.array([0.22,  0.28, 0.52], dtype=float),
    "LEFT_REF_WORLD": np.array([0.73, -0.17, 0.605], dtype=float),
    "RIGHT_REF_WORLD": np.array([0.73,  0.17, 0.605], dtype=float),
    "OBSTACLE_WORLD": np.array([0.435, -0.225, 0.555], dtype=float),
    # ========================================================
    # [중요] 장애물 반경은 여기만 바꾸면 됩니다.
    # D_SAFE      : 절대 안전거리. 침범하면 안 되는 최소 거리.
    # D_INFLUENCE : 영향권/시각화 반경. 이 값은 solver cost, viewer sphere, 모든 plot에 자동 반영됩니다.
    # 너무 크게 보이면 D_INFLUENCE만 0.220~0.250 사이에서 조절하세요.
    # ========================================================
    "D_SAFE": 0.070,
    "D_INFLUENCE": 0.240,
    "OBS_WEIGHT": 85000.0,
    "SAFE_VIOLATION_COST_MULT": 160.0,
    "INFLUENCE_COST_MULT": 0.22,
    "USE_HARD_SAFETY_CONSTRAINT": False,
    # Preferred clearance parameters.
    # D_PREF_MAX는 D_INFLUENCE에 자동으로 묶입니다. 따라서 D_INFLUENCE를 바꾸면 D_pref 상한도 같이 바뀝니다.
    # box/rho=0.2는 D_safe보다 조금 큰 선호거리, human/rho=1.0은 D_influence에 가까운 선호거리를 갖도록 설정합니다.
    "AUTO_SYNC_OBSTACLE_ZONE_PARAMS": True,
    "D_PREF_MIN_MARGIN": 0.035,
    "D_PREF_MIN": None,
    "D_PREF_MAX": None,
    "D_PREF_BASE_MARGIN": 0.035,
    "D_PREF_RHO_MARGIN": 0.145,
    "D_PREF_FORCE_MARGIN": 0.030,
    "W_PREF_BASE": 0.45,
    "W_PREF_RHO": 0.55,
    "W_PREF_COP_RELIEF": 0.18,
    "W_PREF_MIN": 0.15,
    "W_PREF_MAX": 1.50,
}

PAPER_SCENARIOS = {
    "P0_ORIGINAL_NO_OBS": {
        "_desc": "Original-style cooperative/force NMPCC without obstacle cost. Used to show why obstacle avoidance is needed.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": False,
        "RHO_OBS": 1.0,
        "RHO_OBJ": 0.5,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.10,
        "ETA_COP_TRACK": 0.35, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.35, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.35, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "PAPER_READY", "P0_original_no_obstacle"),
    },
    "P1_FIXED_OBS_BASELINE": {
        "_desc": "Fixed obstacle cost baseline. Obstacle avoidance exists, but no adaptive preferred clearance.",
        "METHOD": "BASELINE_FIXED",
        "USE_OBSTACLE_COST": True,
        "RHO_OBS": 1.0,
        "RHO_OBJ": 0.5,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.10,
        "ETA_COP_TRACK": 0.35, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.35, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.35, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "PAPER_READY", "P1_fixed_obstacle_baseline"),
    },
    "P2_PROPOSED_HUMAN_OBS": {
        "_desc": "Scenario 1: Proposed method with human/high-risk obstacle. rho_obs=1.0 makes D_pref large; expected larger clearance around the obstacle.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": True,
        "RHO_OBS": 1.0,
        "RHO_OBJ": 0.5,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.10,
        "ETA_COP_TRACK": 0.35, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.35, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.35, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "논문_시나리오별", "시나리오1_사람장애물_제안방법_Dpref빨간표시_FIXED"),
    },
    "P3_PROPOSED_BOX_OBS": {
        "_desc": "Scenario 2: Proposed method with box/low-risk obstacle. rho_obs=0.2 makes D_pref smaller; expected safe but closer trajectory than the human-obstacle case.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": True,
        "RHO_OBS": 0.2,
        "RHO_OBJ": 0.5,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.10,
        "ETA_COP_TRACK": 0.35, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.35, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.35, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "논문_시나리오별", "시나리오2_박스장애물_제안방법"),
    },
    "P4_COOP_SYNC_OBS": {
        "_desc": "Scenario 3: cooperation-dominant obstacle avoidance with left-side reachable geometry.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": True,
        "RHO_OBS": 0.6,
        "RHO_OBJ": 0.7,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_STABILITY_COST": False,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,

        # 왼팔 작업을 왼팔 베이스 쪽(y 음수 방향)으로 확 이동
        "LEFT_START_WORLD": np.array([0.30, -0.19, 0.52], dtype=float),
        "RIGHT_START_WORLD": np.array([0.32,  0.10, 0.52], dtype=float),

        "LEFT_REF_WORLD": np.array([0.62, -0.10, 0.505], dtype=float),
        "RIGHT_REF_WORLD": np.array([0.63,  0.19, 0.505], dtype=float),

        # 장애물은 왼팔 경로 중간에 배치
        "OBSTACLE_WORLD": np.array([0.46, -0.20, 0.512], dtype=float),

        "D_SAFE": 0.065,
        "D_INFLUENCE": 0.210,
        "OBS_WEIGHT": 82000.0,
        "SAFE_VIOLATION_COST_MULT": 160.0,

        # 협력 모드 유지
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.10,

        "ETA_COP_TRACK": 0.80, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.80,  "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.80, "ETA_F_FORCE": 0.0,

        "LEFT_ENV_OFFSET_FROM_REF": np.zeros(3),
        "RIGHT_ENV_OFFSET_FROM_REF": np.zeros(3),

        "PLOT_DIR_NAME": os.path.join(
            "My_simulation_results",
            "논문_시나리오별",
            "시나리오3_협력모드_장애물회피_왼쪽이동"
        ),
    },
    "P5_FORCE_INDEX_OFF": {
        "_desc": "Force comparison baseline. eta_f=0, r_env != r_ref, so final force does not converge to zero.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": False,
        "RHO_OBS": 0.2,
        "RHO_OBJ": 0.5,
        "USE_RELATIVE_OBJECT_STABILITY_COST": False,
        "USE_FORCE_STABILITY_COST": False,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": False,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 8.0,
        "ETA_RAMP_TIME": 0.10,
        "ETA_COP_TRACK": 0.0, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.0, "ETA_F_COOP": 0.0,
        "ETA_COP_FORCE": 0.0, "ETA_F_FORCE": 0.0,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.055, 0.00], dtype=float),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.055, 0.00], dtype=float),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "PAPER_READY", "P5_force_index_off"),
    },
    "P6_FORCE_INDEX_ON": {
        "_desc": "Force priority case. eta_f is high over the whole horizon; EE should move toward r_env and force norm should decrease.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": False,
        "RHO_OBS": 0.2,
        "RHO_OBJ": 0.5,
        "USE_RELATIVE_OBJECT_STABILITY_COST": False,
        "USE_FORCE_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": True,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 0.0,
        "ETA_RAMP_TIME": 0.10,
        "ETA_COP_TRACK": 0.0, "ETA_F_TRACK": 0.85,
        "ETA_COP_COOP": 0.0, "ETA_F_COOP": 0.85,
        "ETA_COP_FORCE": 0.0, "ETA_F_FORCE": 0.85,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.055, 0.00], dtype=float),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.055, 0.00], dtype=float),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "PAPER_READY", "P6_force_index_on"),
    },
    "P7_SOFT_OBJECT_FULL": {
        "_desc": "Integrated scenario: human obstacle + soft object. Focus on obstacle distance, e_cop, force norm, and smoothness.",
        "METHOD": "PROPOSED",
        "USE_OBSTACLE_COST": True,
        "RHO_OBS": 1.0,
        "RHO_OBJ": 1.0,
        "USE_RELATIVE_OBJECT_STABILITY_COST": True,
        "USE_FORCE_STABILITY_COST": True,
        "USE_FORCE_SMOOTH_TORQUE_DELTA_COST": True,
        "T_TRACK_END": 0.0,
        "T_COOP_END": 0.8,
        "ETA_RAMP_TIME": 0.15,
        "ETA_COP_TRACK": 0.55, "ETA_F_TRACK": 0.0,
        "ETA_COP_COOP": 0.65, "ETA_F_COOP": 0.25,
        "ETA_COP_FORCE": 0.60, "ETA_F_FORCE": 0.75,
        "LEFT_ENV_OFFSET_FROM_REF": np.array([0.00, 0.035, 0.00], dtype=float),
        "RIGHT_ENV_OFFSET_FROM_REF": np.array([0.00, -0.035, 0.00], dtype=float),
        "PLOT_DIR_NAME": os.path.join("My_simulation_results", "PAPER_READY", "P7_soft_object_full"),
    },
}


def sync_obstacle_zone_parameters():
    """Keep obstacle-zone parameters consistent after applying a scenario.

    User rule:
        Change only D_SAFE and D_INFLUENCE in COMMON_PAPER_GEOMETRY.
        The solver, viewer, trajectory plots, distance plots, and preferred-clearance upper bound
        will use the same values automatically.
    """
    global D_PREF_MIN, D_PREF_MAX
    if D_INFLUENCE <= D_SAFE:
        raise ValueError(f"D_INFLUENCE ({D_INFLUENCE}) must be larger than D_SAFE ({D_SAFE}).")
    if AUTO_SYNC_OBSTACLE_ZONE_PARAMS:
        margin = float(D_PREF_MIN_MARGIN)
        # D_PREF_MIN must stay between D_SAFE and D_INFLUENCE.
        D_PREF_MIN = min(D_SAFE + margin, D_INFLUENCE - 1e-3)
        D_PREF_MAX = D_INFLUENCE
    else:
        if D_PREF_MIN is None:
            D_PREF_MIN = D_SAFE + D_PREF_MIN_MARGIN
        if D_PREF_MAX is None:
            D_PREF_MAX = D_INFLUENCE
        if not (D_SAFE < D_PREF_MIN < D_PREF_MAX <= D_INFLUENCE + 1e-9):
            raise ValueError(
                "Check D_PREF_MIN/D_PREF_MAX. Recommended: D_SAFE < D_PREF_MIN < D_PREF_MAX <= D_INFLUENCE."
            )


def apply_paper_scenario(name):
    global SCRIPT_VERSION_NAME, PLOT_DIR_NAME
    if not APPLY_PAPER_SCENARIO:
        sync_obstacle_zone_parameters()
        print("[Paper Scenario] APPLY_PAPER_SCENARIO=False. Manual parameters are used.")
        print("D_SAFE:", D_SAFE, "| D_INFLUENCE:", D_INFLUENCE, "| D_PREF_MIN:", D_PREF_MIN, "| D_PREF_MAX:", D_PREF_MAX)
        return
    if name not in PAPER_SCENARIOS:
        raise ValueError(f"Unknown PAPER_SCENARIO: {name}. Available: {list(PAPER_SCENARIOS.keys())}")
    cfg = {}
    cfg.update(COMMON_PAPER_GEOMETRY)
    cfg.update(PAPER_SCENARIOS[name])
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        globals()[key] = value
    SCRIPT_VERSION_NAME = f"paper_{name}"
    sync_obstacle_zone_parameters()
    print("\n========== Paper Scenario Applied ==========")
    print("Scenario:", name)
    print("Description:", cfg.get("_desc", ""))
    print("METHOD:", METHOD, "| USE_OBSTACLE_COST:", USE_OBSTACLE_COST)
    print("RHO_OBS:", RHO_OBS, "| RHO_OBJ:", RHO_OBJ)
    print("D_SAFE:", D_SAFE, "| D_INFLUENCE:", D_INFLUENCE, "| D_PREF_MIN:", D_PREF_MIN, "| D_PREF_MAX:", D_PREF_MAX)
    print("Results folder:", PLOT_DIR_NAME)
    print("============================================\n")


apply_paper_scenario(PAPER_SCENARIO)

# ============================================================
# 1. Helpers
# ============================================================
def smoothstep(t, t0, t1):
    if t <= t0: return 0.0
    if t >= t1: return 1.0
    s = (t - t0) / (t1 - t0)
    return s * s * (3.0 - 2.0 * s)

def get_eta_schedule(t):
    a = smoothstep(t, T_TRACK_END, T_TRACK_END + ETA_RAMP_TIME)
    ec1 = (1-a)*ETA_COP_TRACK + a*ETA_COP_COOP
    ef1 = (1-a)*ETA_F_TRACK + a*ETA_F_COOP
    b = smoothstep(t, T_COOP_END, T_COOP_END + ETA_RAMP_TIME)
    ec = (1-b)*ec1 + b*ETA_COP_FORCE
    ef = (1-b)*ef1 + b*ETA_F_FORCE
    mode = "Tracking" if t < T_TRACK_END else ("Cooperation" if t < T_COOP_END else "Force/Impedance")
    return float(ec), float(ef), mode

def get_joint_indices(model, joint_names):
    qpos_ids, qvel_ids = [], []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0: raise RuntimeError(f"Joint not found: {name}")
        qpos_ids.append(model.jnt_qposadr[jid])
        qvel_ids.append(model.jnt_dofadr[jid])
    return np.array(qpos_ids, dtype=int), np.array(qvel_ids, dtype=int)

def get_actuator_indices(model, actuator_names):
    out = []
    for name in actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0: raise RuntimeError(f"Actuator not found: {name}")
        out.append(aid)
    return np.array(out, dtype=int)

def get_body_id(model, body_name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0: raise RuntimeError(f"Body not found: {body_name}")
    return bid

def get_mass_matrix_arm(model, data, qvel_ids):
    M_full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, M_full, data.qM)
    return M_full[np.ix_(qvel_ids, qvel_ids)].copy()

def get_body_rotation(data, body_id):
    return data.xmat[body_id].reshape(3, 3).copy()

def get_body_point_position(data, body_id, local_offset):
    return data.xpos[body_id].copy() + get_body_rotation(data, body_id) @ np.asarray(local_offset, dtype=float)

def get_body_position(data, body_id):
    return data.xpos[body_id].copy()

def get_body_jacobian_pos(model, data, body_id, qvel_ids):
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
    return jacp[:, qvel_ids].copy()

def get_body_point_jacobian_pos(model, data, body_id, local_offset, qvel_ids):
    point_world = get_body_point_position(data, body_id, local_offset)
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, point_world, body_id)
    return jacp[:, qvel_ids].copy()

def linear_point_ca(q, q_lin, p0, J0):
    return p0 + J0 @ (q - q_lin)

def preferred_clearance_ca(eta_f):
    """Effective preferred clearance distance.

    D_SAFE는 절대 안전거리이고, D_pref는 "가능하면 이 거리 밖으로 지나가라"는 선호 회피거리입니다.
    사람/고위험 장애물(RHO_OBS↑)일수록 D_pref가 커져서 더 멀리서 회피합니다.
    힘 안전 상황(eta_f↑)에서는 고위험 장애물에 대해 D_pref를 조금 더 키웁니다.
    """
    d = D_SAFE + D_PREF_BASE_MARGIN + D_PREF_RHO_MARGIN * RHO_OBS + D_PREF_FORCE_MARGIN * eta_f * RHO_OBS
    return ca.fmax(D_PREF_MIN, ca.fmin(D_PREF_MAX, d))


def preferred_clearance_np(eta_f):
    d = D_SAFE + D_PREF_BASE_MARGIN + D_PREF_RHO_MARGIN * RHO_OBS + D_PREF_FORCE_MARGIN * eta_f * RHO_OBS
    return float(np.clip(d, D_PREF_MIN, D_PREF_MAX))


def preferred_weight_ca(eta_cop, eta_f):
    """Preferred-zone cost weight.

    핵심 차이는 D_pref가 만들고, w_pref는 보조 역할입니다.
    저위험 장애물에서는 협력지수가 클 때 약간 완화될 수 있지만,
    고위험 장애물에서는 RHO_OBS가 커서 회피가 충분히 유지됩니다.
    """
    w = W_PREF_BASE + W_PREF_RHO * RHO_OBS - W_PREF_COP_RELIEF * (1.0 - RHO_OBS) * eta_cop
    return ca.fmax(W_PREF_MIN, ca.fmin(W_PREF_MAX, w))


def preferred_weight_np(eta_cop, eta_f):
    w = W_PREF_BASE + W_PREF_RHO * RHO_OBS - W_PREF_COP_RELIEF * (1.0 - RHO_OBS) * eta_cop
    return float(np.clip(w, W_PREF_MIN, W_PREF_MAX))


def risk_gate_ca(eta_pref):
    """lambda_risk = rho_obs * eta_pref."""
    return ca.fmax(0.0, ca.fmin(1.0, RHO_OBS * eta_pref))


def risk_gate_np(eta_pref):
    return float(np.clip(RHO_OBS * eta_pref, 0.0, 1.0))


def obstacle_penalty_ca(p_list, p_obs, d_safe, d_inf, w_influence=None):
    J_violation = 0; J_influence = 0; d_min = 1e6
    for p in p_list:
        dist = ca.sqrt(ca.sumsqr(p - p_obs) + 1e-8)
        d_min = ca.fmin(d_min, dist)
        J_violation += ca.fmax(0, d_safe - dist) ** 2
        J_influence += (ca.fmax(0, d_inf - dist) / (d_inf - d_safe)) ** 2
    eta = ca.fmax(0, ca.fmin(1, (d_inf - d_min) / (d_inf - d_safe)))
    if w_influence is None:
        w_influence = INFLUENCE_COST_MULT
    J = SAFE_VIOLATION_COST_MULT * J_violation + w_influence * J_influence
    return J, eta, d_min

def mult_error_dual_ca(r_i, r_j, r_i_ref, d_ji_ref, f_i, f_i_ref, eta_cop, eta_f):
    # Improved 7-DOF cooperative error: keep desired relative distance.
    e_trac = r_i - r_i_ref
    e_cop = (r_j - r_i) - d_ji_ref
    e_f = (f_i - f_i_ref) / FORCE_SCALE_N
    E_motion = (1.0 - eta_cop) * e_trac - eta_cop * e_cop
    E = (1.0 - eta_f) * E_motion - eta_f * e_f
    return E, e_trac, e_cop, e_f

def mult_error_np(r_i, r_j, r_i_ref, d_ji_ref, f_i, f_i_ref, eta_cop, eta_f):
    e_trac = r_i - r_i_ref
    e_cop = (r_j - r_i) - d_ji_ref
    e_f = (f_i - f_i_ref) / FORCE_SCALE_N
    E_motion = (1.0 - eta_cop) * e_trac - eta_cop * e_cop
    E = (1.0 - eta_f) * E_motion - eta_f * e_f
    return E, e_trac, e_cop, e_f


def solve_ee_position_ik(model, data, qpos_ids, qvel_ids, body_id, target_world, q_seed, arm_name="arm"):
    """Simple damped-least-squares IK for EE tip position only.

    This is used only to place the initial EE tip at LEFT_START_WORLD / RIGHT_START_WORLD.
    It does not control orientation. If final_err is large, choose an easier start point.
    """
    q = np.asarray(q_seed, dtype=float).copy()
    target_world = np.asarray(target_world, dtype=float).copy()
    data.qpos[qpos_ids] = q
    data.qvel[qvel_ids] = 0.0
    mujoco.mj_forward(model, data)

    for it in range(START_IK_MAX_ITER):
        cur = get_body_point_position(data, body_id, EE_LOCAL_OFFSET_IN_HAND)
        err = target_world - cur
        err_norm = float(np.linalg.norm(err))
        if err_norm < START_IK_TOL:
            break
        J = get_body_point_jacobian_pos(model, data, body_id, EE_LOCAL_OFFSET_IN_HAND, qvel_ids)
        A = J @ J.T + (START_IK_DAMPING ** 2) * np.eye(3)
        dq = J.T @ np.linalg.solve(A, err)
        dq = START_IK_STEP_SCALE * dq
        dq = np.clip(dq, -0.08, 0.08)
        q = q + dq
        q = np.minimum(np.maximum(q, Q_MIN_SINGLE), Q_MAX_SINGLE)
        data.qpos[qpos_ids] = q
        data.qvel[qvel_ids] = 0.0
        mujoco.mj_forward(model, data)

    final_pos = get_body_point_position(data, body_id, EE_LOCAL_OFFSET_IN_HAND)
    final_err = float(np.linalg.norm(target_world - final_pos))
    print(f"[Start IK:{arm_name}] target={target_world} | final={final_pos} | final_err={final_err:.5f} m")
    return q, final_pos, final_err

# ============================================================
# 2. Solver
# ============================================================
class DualMirrorCoopForceObsNMPCC:
    def __init__(self, N=MPC_N, dt=MPC_DT):
        self.N = int(N); self.dt = float(dt); self.nx = 28; self.nu = 14
        self.last_solution = None
        print("[Solver Build] actual dual mirror coop/force/obs NMPCC build start", flush=True)
        self._build_solver()
        print("[Solver Build] done", flush=True)

    def _build_solver(self):
        nx, nu, N, dt = self.nx, self.nu, self.N, self.dt
        X = ca.SX.sym("X", nx, N + 1)
        U = ca.SX.sym("U", nu, N)
        P_DIM = 348
        P = ca.SX.sym("P", P_DIM); idx = 0
        x0 = P[idx:idx+28]; idx += 28
        qL_lin = P[idx:idx+7]; idx += 7
        qR_lin = P[idx:idx+7]; idx += 7
        rL_ref = P[idx:idx+3]; idx += 3
        rR_ref = P[idx:idx+3]; idx += 3
        rL_env = P[idx:idx+3]; idx += 3
        rR_env = P[idx:idx+3]; idx += 3
        fL_ref = P[idx:idx+3]; idx += 3
        fR_ref = P[idx:idx+3]; idx += 3
        p_obs = P[idx:idx+3]; idx += 3
        d_RL_ref = P[idx:idx+3]; idx += 3
        d_LR_ref = P[idx:idx+3]; idx += 3
        eta_cop = P[idx]; idx += 1
        eta_f = P[idx]; idx += 1
        obs_weight = P[idx]; idx += 1
        # 이전 실제 입력/힘: 첫 prediction step에서 Delta tau, Delta f cost 계산에 사용
        # tau_prev = 직전 MuJoCo step에서 실제로 적용한 dual-arm torque [14]
        # fL_prev, fR_prev = 직전 measured/virtual force [3], [3]
        tau_prev = P[idx:idx+14]; idx += 14
        fL_prev = P[idx:idx+3]; idx += 3
        fR_prev = P[idx:idx+3]; idx += 3
        ML = ca.reshape(P[idx:idx+49], 7, 7); idx += 49
        MR = ca.reshape(P[idx:idx+49], 7, 7); idx += 49
        biasL = P[idx:idx+7]; idx += 7
        biasR = P[idx:idx+7]; idx += 7
        def unpack():
            nonlocal idx
            p = P[idx:idx+3]; idx += 3
            J = ca.reshape(P[idx:idx+21], 3, 7); idx += 21
            return p, J
        pL4_0, JL4_0 = unpack(); pL6_0, JL6_0 = unpack(); pLh_0, JLh_0 = unpack()
        pR4_0, JR4_0 = unpack(); pR6_0, JR6_0 = unpack(); pRh_0, JRh_0 = unpack()
        if idx != P_DIM: raise RuntimeError((idx, P_DIM))
        Ru = ca.DM(R_TAU); Kenv = ca.DM(K_ENV)
        obj = 0; g = []; lbg = []; ubg = []
        g.append(X[:, 0] - x0); lbg += [0.0]*nx; ubg += [0.0]*nx
        EprevL = None; EprevR = None
        for k in range(N):
            xk = X[:, k]; uk = U[:, k]; xnext = X[:, k+1]
            qL, qLd = xk[0:7], xk[7:14]
            qR, qRd = xk[14:21], xk[21:28]
            tauL, tauR = uk[0:7], uk[7:14]
            pL4 = linear_point_ca(qL, qL_lin, pL4_0, JL4_0)
            pL6 = linear_point_ca(qL, qL_lin, pL6_0, JL6_0)
            rL = linear_point_ca(qL, qL_lin, pLh_0, JLh_0)
            pR4 = linear_point_ca(qR, qR_lin, pR4_0, JR4_0)
            pR6 = linear_point_ca(qR, qR_lin, pR6_0, JR6_0)
            rR = linear_point_ca(qR, qR_lin, pRh_0, JRh_0)
            fL = Kenv @ (rL_env - rL) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
            fR = Kenv @ (rR_env - rR) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
            EL, *_ = mult_error_dual_ca(rL, rR, rL_ref, d_RL_ref, fL, fL_ref, eta_cop, eta_f)
            ER, *_ = mult_error_dual_ca(rR, rL, rR_ref, d_LR_ref, fR, fR_ref, eta_cop, eta_f)
            # ------------------------------------------------------------
            # [1단계] Preferred-clearance risk-aware obstacle cost
            # ------------------------------------------------------------
            # METHOD == "PROPOSED":
            #   장애물 종류 RHO_OBS와 힘지수 eta_f로 D_pref를 만듦.
            #   사람/고위험 장애물은 D_pref가 커져서 더 멀리서부터 피함.
            #   박스/저위험 장애물은 D_pref가 작아져 D_SAFE만 지키며 더 가까이 지나갈 수 있음.
            # METHOD == "BASELINE_FIXED":
            #   기존처럼 D_INFLUENCE와 고정 INFLUENCE_COST_MULT 사용.
            if METHOD == "PROPOSED":
                dPref_ca = preferred_clearance_ca(eta_f)
                wPref_ca = preferred_weight_ca(eta_cop, eta_f)
                JobsL, etaObsL_ca, _ = obstacle_penalty_ca([pL4, pL6, rL], p_obs, D_SAFE, dPref_ca, wPref_ca)
                JobsR, etaObsR_ca, _ = obstacle_penalty_ca([pR4, pR6, rR], p_obs, D_SAFE, dPref_ca, wPref_ca)
                lambdaRiskL_ca = risk_gate_ca(etaObsL_ca)
                lambdaRiskR_ca = risk_gate_ca(etaObsR_ca)
            else:
                JobsL, etaObsL_ca, _ = obstacle_penalty_ca([pL4, pL6, rL], p_obs, D_SAFE, D_INFLUENCE)
                JobsR, etaObsR_ca, _ = obstacle_penalty_ca([pR4, pR6, rR], p_obs, D_SAFE, D_INFLUENCE)
                lambdaRiskL_ca = risk_gate_ca(etaObsL_ca)
                lambdaRiskR_ca = risk_gate_ca(etaObsR_ca)

            lambdaRiskGlobal_ca = ca.fmax(lambdaRiskL_ca, lambdaRiskR_ca)

            if USE_HARD_SAFETY_CONSTRAINT:
                for pp in [pL4, pL6, rL, pR4, pR6, rR]:
                    g.append(ca.sumsqr(pp - p_obs) - D_SAFE**2); lbg.append(0.0); ubg.append(np.inf)

            # ------------------------------------------------------------
            # Joint-space local dynamics and Euler prediction
            # ------------------------------------------------------------
            qLdd = ca.solve(ML, tauL + JLh_0.T @ fL - biasL)
            qRdd = ca.solve(MR, tauR + JRh_0.T @ fR - biasR)
            xpred = xk + dt * ca.vertcat(qLd, qLdd, qRd, qRdd)
            g.append(xnext - xpred); lbg += [0.0]*nx; ubg += [0.0]*nx

            # ------------------------------------------------------------
            # Baseline NMPCC cost: combination error, joint velocity, torque input
            # ------------------------------------------------------------
            obj += W_E * (ca.dot(EL, EL) + ca.dot(ER, ER))
            obj += W_QDOT * (ca.dot(qLd, qLd) + ca.dot(qRd, qRd))
            obj += ca.mtimes([uk.T, Ru, uk])

            if EprevL is not None:
                obj += W_EDOT * (ca.dot((EL-EprevL)/dt, (EL-EprevL)/dt) + ca.dot((ER-EprevR)/dt, (ER-EprevR)/dt))
            EprevL, EprevR = EL, ER

            # ------------------------------------------------------------
            # [2단계] Object-stability cooperative cost
            # ------------------------------------------------------------
            # e_rel    = (rR - rL) - desired_relative_distance
            # edot_rel = vR - vL, where v = J_ee * qdot
            # eta_cop가 커질수록 두 팔 사이 상대거리/상대속도 유지가 강화됨.
            if USE_RELATIVE_OBJECT_STABILITY_COST:
                e_rel = (rR - rL) - d_RL_ref
                vL = JLh_0 @ qLd
                vR = JRh_0 @ qRd
                edot_rel = vR - vL
                obj_gain = (1.0 + A_OBJ_STABILITY * RHO_OBJ)
                obj += W_REL * (1.0 + A_REL * eta_cop) * obj_gain * ca.dot(e_rel, e_rel)
                obj += W_VREL * (1.0 + A_VREL * eta_cop) * obj_gain * ca.dot(edot_rel, edot_rel)

            # ------------------------------------------------------------
            # [3단계] Force-aware smooth torque change cost
            # ------------------------------------------------------------
            # eta_f와 lambda_risk_global이 커질수록 torque를 갑자기 바꾸지 않게 함.
            # k=0은 직전 실제 tau_prev와 비교, k>0은 prediction 내부 U[k-1]와 비교.
            if USE_FORCE_SMOOTH_TORQUE_DELTA_COST:
                uk_prev = tau_prev if k == 0 else U[:, k-1]
                du = uk - uk_prev
                smooth_gain = (1.0 + A_TAU * eta_f) * (1.0 + A_OBJ_TAU * RHO_OBJ) * (1.0 + BETA_RISK_FOR_SMOOTH * lambdaRiskGlobal_ca)
                obj += W_DTAU * smooth_gain * ca.dot(du, du)

            # ------------------------------------------------------------
            # [4단계] Force stability and force-rate cost
            # ------------------------------------------------------------
            # eta_f가 커질수록 f가 f_ref 근처에 머물고, Delta f가 작아지도록 함.
            if USE_FORCE_STABILITY_COST:
                force_gain = (1.0 + A_FORCE_STABLE * eta_f) * (1.0 + A_OBJ_STABILITY * RHO_OBJ)
                obj += W_FORCE_STABLE * force_gain * (ca.dot(fL - fL_ref, fL - fL_ref) + ca.dot(fR - fR_ref, fR - fR_ref))
                if k == 0:
                    dfL = fL - fL_prev
                    dfR = fR - fR_prev
                else:
                    # 직전 prediction step의 force를 local linear model로 재계산
                    xprev = X[:, k-1]
                    qLprev = xprev[0:7]
                    qRprev = xprev[14:21]
                    rLprev = linear_point_ca(qLprev, qL_lin, pLh_0, JLh_0)
                    rRprev = linear_point_ca(qRprev, qR_lin, pRh_0, JRh_0)
                    fLprev_pred = Kenv @ (rL_env - rLprev) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
                    fRprev_pred = Kenv @ (rR_env - rRprev) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
                    dfL = fL - fLprev_pred
                    dfR = fR - fRprev_pred
                obj += W_DFORCE * force_gain * (ca.dot(dfL, dfL) + ca.dot(dfR, dfR))

            if USE_OBSTACLE_COST:
                obj += obs_weight * (JobsL + JobsR)
        # Terminal cost
        qL = X[0:7, N]; qR = X[14:21, N]
        pL4 = linear_point_ca(qL, qL_lin, pL4_0, JL4_0); pL6 = linear_point_ca(qL, qL_lin, pL6_0, JL6_0); rL = linear_point_ca(qL, qL_lin, pLh_0, JLh_0)
        pR4 = linear_point_ca(qR, qR_lin, pR4_0, JR4_0); pR6 = linear_point_ca(qR, qR_lin, pR6_0, JR6_0); rR = linear_point_ca(qR, qR_lin, pRh_0, JRh_0)
        fL = Kenv @ (rL_env - rL) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
        fR = Kenv @ (rR_env - rR) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
        ENL, *_ = mult_error_dual_ca(rL, rR, rL_ref, d_RL_ref, fL, fL_ref, eta_cop, eta_f)
        ENR, *_ = mult_error_dual_ca(rR, rL, rR_ref, d_LR_ref, fR, fR_ref, eta_cop, eta_f)
        if METHOD == "PROPOSED":
            dPref_ca = preferred_clearance_ca(eta_f)
            wPref_ca = preferred_weight_ca(eta_cop, eta_f)
            JobsLN, _, _ = obstacle_penalty_ca([pL4, pL6, rL], p_obs, D_SAFE, dPref_ca, wPref_ca)
            JobsRN, _, _ = obstacle_penalty_ca([pR4, pR6, rR], p_obs, D_SAFE, dPref_ca, wPref_ca)
        else:
            JobsLN, _, _ = obstacle_penalty_ca([pL4, pL6, rL], p_obs, D_SAFE, D_INFLUENCE)
            JobsRN, _, _ = obstacle_penalty_ca([pR4, pR6, rR], p_obs, D_SAFE, D_INFLUENCE)

        obj += W_TERMINAL * W_E * (ca.dot(ENL, ENL) + ca.dot(ENR, ENR))

        # Terminal에서도 상대거리 안정성을 약하게 반영
        if USE_RELATIVE_OBJECT_STABILITY_COST:
            e_rel_N = (rR - rL) - d_RL_ref
            obj += W_TERMINAL * 0.35 * W_REL * (1.0 + A_REL * eta_cop) * (1.0 + A_OBJ_STABILITY * RHO_OBJ) * ca.dot(e_rel_N, e_rel_N)

        if USE_OBSTACLE_COST: obj += W_TERMINAL * obs_weight * (JobsLN + JobsRN)
        opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        nX = nx * (N + 1); nvar = nX + nu * N
        lbx = -np.inf*np.ones(nvar); ubx = np.inf*np.ones(nvar)
        for k in range(N + 1):
            base = nx*k
            lbx[base:base+7] = Q_MIN_SINGLE; ubx[base:base+7] = Q_MAX_SINGLE
            lbx[base+7:base+14] = -QDOT_MAX_SINGLE; ubx[base+7:base+14] = QDOT_MAX_SINGLE
            lbx[base+14:base+21] = Q_MIN_SINGLE; ubx[base+14:base+21] = Q_MAX_SINGLE
            lbx[base+21:base+28] = -QDOT_MAX_SINGLE; ubx[base+21:base+28] = QDOT_MAX_SINGLE
        for k in range(N):
            base = nX + nu*k
            lbx[base:base+14] = -TAU_LIMIT; ubx[base:base+14] = TAU_LIMIT
        nlp = {"x": opt_vars, "f": obj, "g": ca.vertcat(*g), "p": P}
        opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.max_iter": IPOPT_MAX_ITER, "ipopt.tol": IPOPT_TOL, "ipopt.acceptable_tol": 1e-3}
        self.solver = ca.nlpsol("dual_mirror_coop_force_obs_nmpcc", "ipopt", nlp, opts)
        self.lbx = lbx; self.ubx = ubx; self.lbg = np.array(lbg); self.ubg = np.array(ubg)
        self.nX = nX; self.P_DIM = P_DIM

    def make_guess(self, xcur, biasL, biasR):
        Xg = np.tile(xcur.reshape(self.nx, 1), (1, self.N+1))
        Ug = np.tile(np.r_[biasL, biasR].reshape(self.nu, 1), (1, self.N))
        return np.r_[Xg.reshape(-1, order="F"), Ug.reshape(-1, order="F")]

    def solve(self, prm):
        Pvec = np.concatenate([
            prm["x_current"], prm["qL_lin"], prm["qR_lin"], prm["rL_ref"], prm["rR_ref"], prm["rL_env"], prm["rR_env"], prm["fL_ref"], prm["fR_ref"], prm["p_obs"],
            prm["d_RL_ref"], prm["d_LR_ref"], np.array([prm["eta_cop"], prm["eta_f"], prm["obs_weight"]]),
            prm["tau_prev"], prm["fL_prev"], prm["fR_prev"],
            prm["ML"].reshape(-1, order="F"), prm["MR"].reshape(-1, order="F"), prm["biasL"], prm["biasR"],
            prm["pL4"], prm["JL4"].reshape(-1, order="F"), prm["pL6"], prm["JL6"].reshape(-1, order="F"), prm["pLh"], prm["JLh"].reshape(-1, order="F"),
            prm["pR4"], prm["JR4"].reshape(-1, order="F"), prm["pR6"], prm["JR6"].reshape(-1, order="F"), prm["pRh"], prm["JRh"].reshape(-1, order="F"),
        ])
        if len(Pvec) != self.P_DIM: raise RuntimeError(f"P length {len(Pvec)} != {self.P_DIM}")
        x0 = self.make_guess(prm["x_current"], prm["biasL"], prm["biasR"]) if self.last_solution is None else self.last_solution
        ts = time.perf_counter()
        sol = self.solver(x0=x0, lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg, p=Pvec)
        st = time.perf_counter() - ts
        status = self.solver.stats().get("return_status", "unknown")
        sx = np.array(sol["x"]).flatten(); self.last_solution = sx.copy()
        U = sx[self.nX:].reshape((self.nu, self.N), order="F")
        return U[:, 0], st, status

# ============================================================
# 3. Main + plots
# ============================================================
def run_simulation_once():
    print(f"========== main_05_dual_parallel_coop_force_obs_nmpcc_{SCRIPT_VERSION_NAME}.py ==========")
    print("DUAL_XML:", DUAL_XML)
    if not os.path.exists(DUAL_XML):
        raise FileNotFoundError("dual XML not found. Run NMPCC_OBS/tools/make_dual_panda_mirror_xml.py first.")
    model = mujoco.MjModel.from_xml_path(DUAL_XML); data = mujoco.MjData(model)
    qposL, qvelL = get_joint_indices(model, [f"left_joint{i}" for i in range(1,8)])
    qposR, qvelR = get_joint_indices(model, [f"right_joint{i}" for i in range(1,8)])
    actL = get_actuator_indices(model, [f"left_actuator{i}" for i in range(1,8)])
    actR = get_actuator_indices(model, [f"right_actuator{i}" for i in range(1,8)])
    ids = {"L4": get_body_id(model,"left_link4"), "L6": get_body_id(model,"left_link6"), "Lh": get_body_id(model,"left_hand"),
           "R4": get_body_id(model,"right_link4"), "R6": get_body_id(model,"right_link6"), "Rh": get_body_id(model,"right_hand")}
    # ------------------------------------------------------------
    # Initial robot configuration
    # ------------------------------------------------------------
    data.qpos[qposL] = Q_HOME_LEFT
    data.qpos[qposR] = Q_HOME_RIGHT
    data.qvel[qvelL] = 0.0
    data.qvel[qvelR] = 0.0
    for gname in ["left_finger_joint1", "left_finger_joint2", "right_finger_joint1", "right_finger_joint2"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, gname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = GRIPPER_OPEN_Q
    mujoco.mj_forward(model, data)

    # START_POINT_MODE == "manual_ee_xyz"이면 코드 맨 위의 LEFT_START_WORLD / RIGHT_START_WORLD로
    # EE tip 시작점을 맞춘 뒤 시작합니다. 즉 파란 start marker와 실제 EE가 같은 곳에서 시작합니다.
    if START_POINT_MODE == "manual_ee_xyz":
        qL_ik, _, errL_ik = solve_ee_position_ik(model, data, qposL, qvelL, ids["Lh"], LEFT_START_WORLD, Q_HOME_LEFT, "left")
        qR_ik, _, errR_ik = solve_ee_position_ik(model, data, qposR, qvelR, ids["Rh"], RIGHT_START_WORLD, Q_HOME_RIGHT, "right")
        data.qpos[qposL] = qL_ik
        data.qpos[qposR] = qR_ik
        data.qvel[qvelL] = 0.0
        data.qvel[qvelR] = 0.0
        mujoco.mj_forward(model, data)
        if errL_ik > 0.03 or errR_ik > 0.03:
            print("[WARN] Start IK error is large. Move LEFT_START_WORLD/RIGHT_START_WORLD closer to reachable workspace.")

    rL_init = get_body_point_position(data, ids["Lh"], EE_LOCAL_OFFSET_IN_HAND)
    rR_init = get_body_point_position(data, ids["Rh"], EE_LOCAL_OFFSET_IN_HAND)

    # 목표점 선택: manual_world이면 코드 위의 LEFT_REF_WORLD/RIGHT_REF_WORLD를 그대로 사용합니다.
    if TASK_POINT_MODE == "manual_world":
        rL_ref = LEFT_REF_WORLD.copy()
        rR_ref = RIGHT_REF_WORLD.copy()
    else:
        rL_ref = rL_init + LEFT_REF_OFFSET_FROM_INIT
        rR_ref = rR_init + RIGHT_REF_OFFSET_FROM_INIT
    rL_env = rL_ref + LEFT_ENV_OFFSET_FROM_REF; rR_env = rR_ref + RIGHT_ENV_OFFSET_FROM_REF
    p_obs = 0.5*(rL_ref + rR_ref) + OBSTACLE_LATERAL_OFFSET if OBSTACLE_MODE == "between_targets" else OBSTACLE_WORLD.copy()
    d_RL_ref = rR_ref - rL_ref; d_LR_ref = rL_ref - rR_ref
    print("\n[Initial]")
    print("rL_init:", rL_init); print("rR_init:", rR_init)
    print("rL_ref :", rL_ref); print("rR_ref :", rR_ref)
    print("d_RL_ref:", d_RL_ref); print("obstacle:", p_obs, "D_SAFE:", D_SAFE, "D_INFLUENCE:", D_INFLUENCE)
    print("This is actual dual XML. Right arm is not virtual; both bases face the SAME direction (parallel mounting).")
    print("[Method]", METHOD, "rho_obs=", RHO_OBS, "rho_obj=", RHO_OBJ)
    print("[Object/force stability costs]",
          "relative=", USE_RELATIVE_OBJECT_STABILITY_COST,
          "tau_delta=", USE_FORCE_SMOOTH_TORQUE_DELTA_COST,
          "force_stable=", USE_FORCE_STABILITY_COST)
    nmpcc = DualMirrorCoopForceObsNMPCC()
    logs = {k: [] for k in ["time","rL","rR","tau","forceL","forceR","distL","distR",
                              "eta_obs","risk_gate","d_pref","eta_cop","eta_f","err",
                              "rel_err","rel_vel_err","force_delta","tau_delta",
                              "solve_time","status","w_obs"]}
    tau_cmd = np.r_[data.qfrc_bias[qvelL], data.qfrc_bias[qvelR]]
    last_solve_time = 0.0; last_status = "not_solved_yet"; step_count = 0; max_steps = int(MAX_SIM_TIME / model.opt.timestep)
    def draw_markers(viewer):
        viewer.user_scn.ngeom = 0
        for pos, rgba, rad in [(rL_init,[0,0.2,1,0.9],0.025),(rR_init,[0,0.2,1,0.9],0.025),(rL_ref,[0,1,0,0.85],0.03),(rR_ref,[0,1,0,0.85],0.03),(p_obs,[1,0,0,0.23],D_SAFE),(p_obs,[1,0.5,0,0.07],D_INFLUENCE)]:
            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [rad,0,0], pos, np.eye(3).flatten(), rgba)
            viewer.user_scn.ngeom += 1
    def sim_step(viewer=None):
        nonlocal step_count, tau_cmd, last_solve_time, last_status
        t = step_count * model.opt.timestep; eta_cop, eta_f, mode = get_eta_schedule(t)
        qL = data.qpos[qposL].copy(); qR = data.qpos[qposR].copy(); qLd = data.qvel[qvelL].copy(); qRd = data.qvel[qvelR].copy()
        xcur = np.r_[qL, qLd, qR, qRd]
        ML = get_mass_matrix_arm(model, data, qvelL); MR = get_mass_matrix_arm(model, data, qvelR)
        biasL = data.qfrc_bias[qvelL].copy(); biasR = data.qfrc_bias[qvelR].copy()
        pL4 = get_body_position(data, ids["L4"]); pL6 = get_body_position(data, ids["L6"]); pLh = get_body_point_position(data, ids["Lh"], EE_LOCAL_OFFSET_IN_HAND)
        pR4 = get_body_position(data, ids["R4"]); pR6 = get_body_position(data, ids["R6"]); pRh = get_body_point_position(data, ids["Rh"], EE_LOCAL_OFFSET_IN_HAND)
        JL4 = get_body_jacobian_pos(model, data, ids["L4"], qvelL); JL6 = get_body_jacobian_pos(model, data, ids["L6"], qvelL); JLh = get_body_point_jacobian_pos(model, data, ids["Lh"], EE_LOCAL_OFFSET_IN_HAND, qvelL)
        JR4 = get_body_jacobian_pos(model, data, ids["R4"], qvelR); JR6 = get_body_jacobian_pos(model, data, ids["R6"], qvelR); JRh = get_body_point_jacobian_pos(model, data, ids["Rh"], EE_LOCAL_OFFSET_IN_HAND, qvelR)
        fL_np = K_ENV @ (rL_env - pLh) if USE_ENV_FORCE_IN_PLANT else np.zeros(3); fR_np = K_ENV @ (rR_env - pRh) if USE_ENV_FORCE_IN_PLANT else np.zeros(3)
        # 이번 MPC solve 직전 실제로 사용 중이던 torque command.
        # log에서 Delta tau를 계산할 때 사용합니다.
        tau_prev_for_log = tau_cmd.copy()
        if step_count % SOLVE_EVERY == 0:
            try:
                tau_cmd, last_solve_time, last_status = nmpcc.solve({"x_current":xcur,"qL_lin":qL,"qR_lin":qR,"rL_ref":rL_ref,"rR_ref":rR_ref,"rL_env":rL_env,"rR_env":rR_env,"fL_ref":F_REF_LEFT,"fR_ref":F_REF_RIGHT,"p_obs":p_obs,"d_RL_ref":d_RL_ref,"d_LR_ref":d_LR_ref,"eta_cop":eta_cop,"eta_f":eta_f,"obs_weight":OBS_WEIGHT,"tau_prev":tau_cmd.copy(),"fL_prev":fL_np.copy(),"fR_prev":fR_np.copy(),"ML":ML,"MR":MR,"biasL":biasL,"biasR":biasR,"pL4":pL4,"JL4":JL4,"pL6":pL6,"JL6":JL6,"pLh":pLh,"JLh":JLh,"pR4":pR4,"JR4":JR4,"pR6":pR6,"JR6":JR6,"pRh":pRh,"JRh":JRh})
            except Exception as e:
                print("[MPC FAILED]", repr(e), flush=True); tau_cmd = np.r_[biasL,biasR]; last_solve_time = -1; last_status = "failed"
        tau_cmd = np.clip(tau_cmd, -TAU_LIMIT, TAU_LIMIT)
        data.qfrc_applied[:] = 0
        if USE_ENV_FORCE_IN_PLANT:
            data.qfrc_applied[qvelL] = JLh.T @ fL_np; data.qfrc_applied[qvelR] = JRh.T @ fR_np
        data.ctrl[actL] = tau_cmd[:7]; data.ctrl[actR] = tau_cmd[7:]
        for aname in ["left_actuator8","right_actuator8"]:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid >= 0: data.ctrl[aid] = GRIPPER_CTRL
        if viewer is not None: draw_markers(viewer)
        mujoco.mj_step(model, data)
        if viewer is not None: viewer.sync()
        pL4a = get_body_position(data, ids["L4"]); pL6a = get_body_position(data, ids["L6"]); rLa = get_body_point_position(data, ids["Lh"], EE_LOCAL_OFFSET_IN_HAND)
        pR4a = get_body_position(data, ids["R4"]); pR6a = get_body_position(data, ids["R6"]); rRa = get_body_point_position(data, ids["Rh"], EE_LOCAL_OFFSET_IN_HAND)
        fLa = K_ENV @ (rL_env - rLa) if USE_ENV_FORCE_IN_PLANT else np.zeros(3); fRa = K_ENV @ (rR_env - rRa) if USE_ENV_FORCE_IN_PLANT else np.zeros(3)
        EL,eL,ecL,efL = mult_error_np(rLa,rRa,rL_ref,d_RL_ref,fLa,F_REF_LEFT,eta_cop,eta_f); ER,eR,ecR,efR = mult_error_np(rRa,rLa,rR_ref,d_LR_ref,fRa,F_REF_RIGHT,eta_cop,eta_f)
        dL = [float(np.linalg.norm(p-p_obs)) for p in [pL4a,pL6a,rLa]]; dR = [float(np.linalg.norm(p-p_obs)) for p in [pR4a,pR6a,rRa]]
        if METHOD == "PROPOSED":
            d_pref_now = preferred_clearance_np(eta_f)
            etaL = float(np.clip((d_pref_now-min(dL))/(d_pref_now-D_SAFE),0,1))
            etaR = float(np.clip((d_pref_now-min(dR))/(d_pref_now-D_SAFE),0,1))
            wObsL = preferred_weight_np(eta_cop, eta_f)
            wObsR = preferred_weight_np(eta_cop, eta_f)
            riskL = risk_gate_np(etaL)
            riskR = risk_gate_np(etaR)
        else:
            d_pref_now = D_INFLUENCE
            etaL = float(np.clip((D_INFLUENCE-min(dL))/(D_INFLUENCE-D_SAFE),0,1))
            etaR = float(np.clip((D_INFLUENCE-min(dR))/(D_INFLUENCE-D_SAFE),0,1))
            wObsL, wObsR = INFLUENCE_COST_MULT, INFLUENCE_COST_MULT
            riskL, riskR = risk_gate_np(etaL), risk_gate_np(etaR)

        rel_err = (rRa - rLa) - d_RL_ref
        vLa = JLh @ data.qvel[qvelL].copy()
        vRa = JRh @ data.qvel[qvelR].copy()
        rel_vel_err = vRa - vLa
        force_delta = np.r_[fLa - fL_np, fRa - fR_np]
        tau_delta = tau_cmd - tau_prev_for_log

        logs["time"].append(t); logs["rL"].append(rLa); logs["rR"].append(rRa); logs["tau"].append(tau_cmd.copy()); logs["forceL"].append(fLa); logs["forceR"].append(fRa); logs["distL"].append(dL); logs["distR"].append(dR); logs["eta_obs"].append([etaL,etaR,max(etaL,etaR)]); logs["risk_gate"].append([riskL,riskR,max(riskL,riskR)]); logs["d_pref"].append(d_pref_now); logs["eta_cop"].append(eta_cop); logs["eta_f"].append(eta_f); logs["err"].append([np.linalg.norm(eL),np.linalg.norm(eR),np.linalg.norm(ecL),np.linalg.norm(ecR),np.linalg.norm(EL),np.linalg.norm(ER)]); logs["rel_err"].append(np.linalg.norm(rel_err)); logs["rel_vel_err"].append(np.linalg.norm(rel_vel_err)); logs["force_delta"].append(np.linalg.norm(force_delta)); logs["tau_delta"].append(np.linalg.norm(tau_delta)); logs["solve_time"].append(last_solve_time); logs["status"].append(last_status); logs["w_obs"].append([wObsL, wObsR, max(wObsL, wObsR)])
        if step_count % PRINT_EVERY == 0:
            print(f"step={step_count:5d} | t={t: .3f}s | mode={mode:15s} | eta_cop={eta_cop:.3f} eta_f={eta_f:.3f} | |eL|={np.linalg.norm(eL):.4f} | |eR|={np.linalg.norm(eR):.4f} | |rel|={np.linalg.norm(rel_err):.4f} | dObsL={min(dL):.4f} dObsR={min(dR):.4f} | etaPref=({etaL:.2f},{etaR:.2f}) | risk=({riskL:.2f},{riskR:.2f}) | Dpref={d_pref_now:.3f} | wPref=({wObsL:.2f},{wObsR:.2f}) | max|tau|={np.max(np.abs(tau_cmd)):.2f} | solve={last_solve_time:.4f}s/{last_status}", flush=True)
        step_count += 1
    print("\n[Run] actual dual SAME-DIRECTION XML + coop/force/obstacle NMPCC")
    if RUN_VIEWER:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            if VIEWER_START_DELAY_SECONDS > 0:
                t0 = time.time()
                while viewer.is_running() and time.time()-t0 < VIEWER_START_DELAY_SECONDS:
                    draw_markers(viewer); viewer.sync(); time.sleep(REALTIME_SLEEP)
            while viewer.is_running() and step_count < max_steps:
                sim_step(viewer); time.sleep(REALTIME_SLEEP)
    else:
        while step_count < max_steps: sim_step(None)
    print("\n[Simulation Done]")
    result = {
        "logs": logs,
        "rL_init": rL_init,
        "rR_init": rR_init,
        "rL_ref": rL_ref,
        "rR_ref": rR_ref,
        "rL_env": rL_env,
        "rR_env": rR_env,
        "p_obs": p_obs,
        "D_SAFE": D_SAFE,
        "D_INFLUENCE": D_INFLUENCE,
        "D_PREF_MIN": D_PREF_MIN,
        "D_PREF_MAX": D_PREF_MAX,
        "METHOD": METHOD,
        "USE_OBSTACLE_COST": USE_OBSTACLE_COST,
        "RHO_OBS": RHO_OBS,
        "RHO_OBJ": RHO_OBJ,
        "ETA_COP_FORCE": ETA_COP_FORCE,
        "ETA_F_FORCE": ETA_F_FORCE,
        "SCRIPT_VERSION_NAME": SCRIPT_VERSION_NAME,
        "PLOT_DIR_NAME": PLOT_DIR_NAME,
    }
    if PLOT_AFTER_SIM:
        plot_results(logs, rL_init, rR_init, rL_ref, rR_ref, rL_env, rR_env, p_obs)
    return result


# ============================================================
# 4. Plot helper - obstacle safe/influence sphere visualization
# ============================================================
def set_axes_equal_3d(ax):
    """Make 3D axes have equal scale so spheres look like spheres."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    max_range = max(x_range, y_range, z_range)

    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)

    ax.set_xlim3d([x_mid - max_range / 2, x_mid + max_range / 2])
    ax.set_ylim3d([y_mid - max_range / 2, y_mid + max_range / 2])
    ax.set_zlim3d([z_mid - max_range / 2, z_mid + max_range / 2])


def draw_sphere_surface(ax, center, radius, alpha=0.15, label=None):
    """Draw a sphere surface in a 3D matplotlib axis."""
    center = np.asarray(center, dtype=float)
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 18)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, linewidth=0.25, alpha=alpha, shade=False)
    if label is not None:
        # Matplotlib surface objects do not always appear nicely in legends.
        # Add an invisible point only for legend text.
        ax.scatter([], [], [], label=label)


def draw_circle_2d(ax, center_2d, radius, linestyle="-", linewidth=2.0, label=None, color=None):
    """Draw obstacle radius circle in 2D projection plots."""
    center_2d = np.asarray(center_2d, dtype=float)
    th = np.linspace(0.0, 2.0 * np.pi, 200)
    x = center_2d[0] + radius * np.cos(th)
    y = center_2d[1] + radius * np.sin(th)
    ax.plot(x, y, linestyle=linestyle, linewidth=linewidth, label=label, color=color)


def plot_results(logs, rL_init, rR_init, rL_ref, rR_ref, rL_env, rR_env, p_obs):
    # Paper-ready plot style. Matplotlib supports LaTeX-like mathtext without external LaTeX.
    plt.rcParams.update({
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "legend.fontsize": 10,
        "figure.dpi": 120,
    })
    plot_dir = os.path.join(ROBOTIC_ARM_DIR, "NMPCC_OBS", PLOT_DIR_NAME)
    if SAVE_PLOTS:
        os.makedirs(plot_dir, exist_ok=True)

    def savefig(name):
        if SAVE_PLOTS:
            path = os.path.join(plot_dir, name)
            plt.savefig(path, dpi=180)
            print("[Saved]", path)

    t = np.array(logs["time"])
    rL = np.array(logs["rL"])
    rR = np.array(logs["rR"])
    tau = np.array(logs["tau"])
    distL = np.array(logs["distL"])
    distR = np.array(logs["distR"])
    eta = np.array(logs["eta_obs"])
    err = np.array(logs["err"])
    forceL = np.array(logs["forceL"])
    forceR = np.array(logs["forceR"])
    solve = np.array(logs["solve_time"])
    w_obs_log = np.array(logs.get("w_obs", []))
    risk_log = np.array(logs.get("risk_gate", []))
    d_pref_log = np.array(logs.get("d_pref", []))

    # ------------------------------------------------------------
    # Plot helper: effective preferred clearance boundary
    # - Box obstacle:  D_pref ~= 0.134 m
    # - Human obstacle: D_pref ~= D_influence
    # D_pref is taken from the simulation log, so it is not hard-coded.
    # ------------------------------------------------------------
    d_pref_scalar = None
    show_dpref_boundary = False
    if d_pref_log.size > 0:
        d_pref_log = np.asarray(d_pref_log, dtype=float)
        if np.all(np.isfinite(d_pref_log)):
            show_dpref_boundary = True
            # In P2/P3, D_pref is almost constant. In P7, it may vary with eta_f.
            if np.nanmax(d_pref_log) - np.nanmin(d_pref_log) < 1e-6:
                d_pref_scalar = float(np.nanmean(d_pref_log))

    def add_distance_boundaries(t_axis):
        """
        Draw D_safe, D_inf, and D_pref horizontal boundaries on distance plots.

        In the human-obstacle scenario, D_pref is almost identical to D_inf.
        Therefore, D_inf is drawn first, and D_pref is drawn last with a red
        dash-dot line so that D_pref remains visible in the paper figure.
        """
        plt.axhline(
            D_SAFE,
            linestyle="-",
            linewidth=2.2,
            color="tab:blue",
            label=f"D_safe = {D_SAFE:.3f} m"
        )

        plt.axhline(
            D_INFLUENCE,
            linestyle="--",
            linewidth=2.0,
            color="tab:purple",
            label=f"D_inf = {D_INFLUENCE:.3f} m"
        )

        if show_dpref_boundary:
            if d_pref_scalar is not None:
                if abs(d_pref_scalar - D_INFLUENCE) > 1e-4:
                    dpref_label = f"D_pref = {d_pref_scalar:.3f} m"
                else:
                    dpref_label = f"D_pref ≈ D_inf = {d_pref_scalar:.3f} m"
                plt.axhline(
                    d_pref_scalar,
                    linestyle="-.",
                    linewidth=2.6,
                    color="tab:red",
                    label=dpref_label
                )
            else:
                plt.plot(
                    t_axis,
                    d_pref_log,
                    linestyle="-.",
                    linewidth=2.6,
                    color="tab:red",
                    label="D_pref(t)"
                )

    def add_distance_regions(t_axis, add_labels=True):
        """Shade unsafe, preferred-cost, and outer influence regions."""
        plt.fill_between(
            t_axis,
            0,
            D_SAFE,
            alpha=0.10,
            label="Unsafe region" if add_labels else None
        )

        if d_pref_scalar is not None and abs(d_pref_scalar - D_INFLUENCE) > 1e-4:
            plt.fill_between(
                t_axis,
                D_SAFE,
                d_pref_scalar,
                alpha=0.08,
                label="Preferred-cost region" if add_labels else None
            )
            plt.fill_between(
                t_axis,
                d_pref_scalar,
                D_INFLUENCE,
                alpha=0.04,
                label="Outer influence region" if add_labels else None
            )
        else:
            plt.fill_between(
                t_axis,
                D_SAFE,
                D_INFLUENCE,
                alpha=0.07,
                label="Influence region" if add_labels else None
            )

    def draw_dpref_circle_if_needed(ax, center_2d):
        """
        Draw the D_pref circle.

        In the human-obstacle scenario, D_pref can overlap D_inf.
        For paper figures, D_pref must still be visible. Therefore, this function
        always draws D_pref in red dash-dot style and should be called after
        the D_inf circle.
        """
        if show_dpref_boundary and d_pref_scalar is not None:
            if abs(d_pref_scalar - D_INFLUENCE) > 1e-4:
                dpref_label = f"D_pref ({d_pref_scalar:.3f} m)"
            else:
                dpref_label = f"D_pref ≈ D_inf ({d_pref_scalar:.3f} m)"
            draw_circle_2d(
                ax,
                center_2d,
                d_pref_scalar,
                linestyle="-.",
                linewidth=2.6,
                label=dpref_label,
                color="tab:red",
            )

    rel_err_log = np.array(logs.get("rel_err", []))
    rel_vel_err_log = np.array(logs.get("rel_vel_err", []))
    force_delta_log = np.array(logs.get("force_delta", []))
    tau_delta_log = np.array(logs.get("tau_delta", []))

    # ------------------------------------------------------------
    # 01. 3D trajectory + safe/influence spheres
    #     Paper-friendly legend: trajectory, start, target, obstacle, safe/influence zone only.
    #     Environment points are intentionally not drawn here.
    # ------------------------------------------------------------
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(rL[:, 0], rL[:, 1], rL[:, 2], label="Left EE trajectory")
    ax.plot(rR[:, 0], rR[:, 1], rR[:, 2], label="Right EE trajectory")
    ax.scatter([rL_init[0], rR_init[0]], [rL_init[1], rR_init[1]], [rL_init[2], rR_init[2]],
               s=80, marker="s", label="Start")
    ax.scatter([rL_ref[0], rR_ref[0]], [rL_ref[1], rR_ref[1]], [rL_ref[2], rR_ref[2]],
               s=80, label="Target")
    ax.scatter(*p_obs, s=90, label="Obstacle")
    draw_sphere_surface(ax, p_obs, D_INFLUENCE, alpha=0.055, label=f"Influence zone ({D_INFLUENCE:.3f} m)")
    draw_sphere_surface(ax, p_obs, D_SAFE, alpha=0.22, label=f"Safe zone ({D_SAFE:.3f} m)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("Dual-arm trajectory with obstacle zones")
    ax.legend(loc="best")
    set_axes_equal_3d(ax)
    plt.tight_layout()
    savefig("01_dual_3d_trajectory_with_obstacle_spheres.png")
    plt.show()

    # ------------------------------------------------------------
    # 02. XY projection + obstacle circles
    #     Environment points are not shown; only start/target/obstacle information remains.
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 7))
    ax = plt.gca()
    ax.plot(rL[:, 0], rL[:, 1], label="Left EE trajectory")
    ax.plot(rR[:, 0], rR[:, 1], label="Right EE trajectory")
    ax.scatter([rL_init[0], rR_init[0]], [rL_init[1], rR_init[1]], marker="s", s=70, label="Start")
    ax.scatter([rL_ref[0], rR_ref[0]], [rL_ref[1], rR_ref[1]], s=70, label="Target")
    ax.scatter([p_obs[0]], [p_obs[1]], s=90, label="Obstacle")
    draw_circle_2d(ax, p_obs[:2], D_SAFE, linestyle="-", linewidth=2.2, label=f"D_safe ({D_SAFE:.3f} m)", color="tab:green")
    draw_circle_2d(ax, p_obs[:2], D_INFLUENCE, linestyle="--", linewidth=2.0, label=f"D_inf ({D_INFLUENCE:.3f} m)", color="tab:purple")
    draw_dpref_circle_if_needed(ax, p_obs[:2])
    ax.axis("equal")
    ax.grid(True)
    ax.legend(loc="best")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("EE trajectory - XY projection")
    plt.tight_layout()
    savefig("02_dual_xy_with_obstacle_radius.png")
    plt.show()

    # ------------------------------------------------------------
    # 03. XZ projection + obstacle circles
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(rL[:, 0], rL[:, 2], label="Left EE trajectory")
    ax.plot(rR[:, 0], rR[:, 2], label="Right EE trajectory")
    ax.scatter([rL_ref[0], rR_ref[0]], [rL_ref[2], rR_ref[2]], s=55, label="Target")
    ax.scatter([p_obs[0]], [p_obs[2]], s=90, label="Obstacle")
    draw_circle_2d(ax, [p_obs[0], p_obs[2]], D_SAFE, linestyle="-", linewidth=2.2, label=f"D_safe ({D_SAFE:.3f} m)", color="tab:green")
    draw_circle_2d(ax, [p_obs[0], p_obs[2]], D_INFLUENCE, linestyle="--", linewidth=2.0, label=f"D_inf ({D_INFLUENCE:.3f} m)", color="tab:purple")
    draw_dpref_circle_if_needed(ax, [p_obs[0], p_obs[2]])
    ax.axis("equal")
    ax.grid(True)
    ax.legend(loc="best")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("EE trajectory - XZ projection")
    plt.tight_layout()
    savefig("03_xz_projection_with_obstacle_radius.png")
    plt.show()

    # ------------------------------------------------------------
    # 04. YZ projection + obstacle circles
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(rL[:, 1], rL[:, 2], label="Left EE trajectory")
    ax.plot(rR[:, 1], rR[:, 2], label="Right EE trajectory")
    ax.scatter([rL_ref[1], rR_ref[1]], [rL_ref[2], rR_ref[2]], s=55, label="Target")
    ax.scatter([p_obs[1]], [p_obs[2]], s=90, label="Obstacle")
    draw_circle_2d(ax, [p_obs[1], p_obs[2]], D_SAFE, linestyle="-", linewidth=2.2, label=f"D_safe ({D_SAFE:.3f} m)", color="tab:green")
    draw_circle_2d(ax, [p_obs[1], p_obs[2]], D_INFLUENCE, linestyle="--", linewidth=2.0, label=f"D_inf ({D_INFLUENCE:.3f} m)", color="tab:purple")
    draw_dpref_circle_if_needed(ax, [p_obs[1], p_obs[2]])
    ax.axis("equal")
    ax.grid(True)
    ax.legend(loc="best")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("EE trajectory - YZ projection")
    plt.tight_layout()
    savefig("04_yz_projection_with_obstacle_radius.png")
    plt.show()

    # ------------------------------------------------------------
    # 05. Tracking / cooperative / combination errors
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    labs = [r"$\|e_{trac,L}\|$", r"$\|e_{trac,R}\|$", r"$\|e_{cop,L}\|$", r"$\|e_{cop,R}\|$", r"$\|E_{mult,L}\|$", r"$\|E_{mult,R}\|$"]
    for i in range(6):
        plt.plot(t, err[:, i], label=labs[i])
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel("norm")
    plt.title(r"Tracking, cooperative, and combination errors")
    plt.tight_layout()
    savefig("05_errors.png")
    plt.show()

    # ------------------------------------------------------------
    # 05a. Tracking errors only - useful for low cooperation index cases
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(t, err[:, 0], label=r"$\|e_{trac,L}\|$")
    plt.plot(t, err[:, 1], label=r"$\|e_{trac,R}\|$")
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel("position error norm [m]")
    plt.title(r"Tracking error")
    plt.tight_layout()
    savefig("05a_tracking_errors_only.png")
    plt.show()

    # ------------------------------------------------------------
    # 05b. Cooperative errors only - important for synchronization/cooperation mode
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(t, err[:, 2], label=r"$\|e_{cop,L}\|$")
    plt.plot(t, err[:, 3], label=r"$\|e_{cop,R}\|$")
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel("cooperative error norm [m]")
    plt.title(r"Cooperative error")
    plt.tight_layout()
    savefig("05b_cooperative_errors_only.png")
    plt.show()

    # ------------------------------------------------------------
    # 06. Obstacle distance by selected left-arm points
    #     Paper figure request: show only L4, L6, and Left EE as solid lines.
    #     Right-arm distances are omitted from this figure to focus on the arm that meets the obstacle.
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    for i, lab in enumerate(["L4", "L6", "Left EE"]):
        plt.plot(t, distL[:, i], label=lab)
    add_distance_boundaries(t)
    add_distance_regions(t, add_labels=True)
    plt.grid(True)
    plt.legend(ncol=2)
    plt.xlabel("time [s]")
    plt.ylabel("distance to obstacle center [m]")
    plt.title("Distance from obstacle to selected robot points")
    plt.tight_layout()
    savefig("06_obstacle_distances_with_zones.png")
    plt.show()

    # ------------------------------------------------------------
    # 07. Minimum distance per arm
    # ------------------------------------------------------------
    minL = np.min(distL, axis=1)
    minR = np.min(distR, axis=1)
    plt.figure(figsize=(9, 5))
    plt.plot(t, minL, label="min distance - left arm")
    plt.plot(t, minR, label="min distance - right arm")
    add_distance_boundaries(t)
    add_distance_regions(t, add_labels=False)
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel("minimum distance [m]")
    plt.title("Minimum Obstacle Distance per Arm")
    plt.tight_layout()
    savefig("07_min_obstacle_distance_per_arm.png")
    plt.show()

    # ------------------------------------------------------------
    # 08. Obstacle safety index
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(t, eta[:, 0], label=r"$\eta_{pref,L}$")
    plt.plot(t, eta[:, 1], label=r"$\eta_{pref,R}$")
    plt.plot(t, eta[:, 2], label=r"$\eta_{pref,global}$")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel(r"$\eta_{pref}$")
    plt.title(r"Preferred-clearance index")
    plt.tight_layout()
    savefig("08_eta_obs.png")
    plt.show()

    # ------------------------------------------------------------
    # 08-1. Risk gate lambda_risk = rho_obs * eta_obs
    # ------------------------------------------------------------
    if risk_log.size > 0:
        plt.figure(figsize=(8, 4))
        plt.plot(t, risk_log[:, 0], label=r"$\lambda_{risk,L}$")
        plt.plot(t, risk_log[:, 1], label=r"$\lambda_{risk,R}$")
        plt.plot(t, risk_log[:, 2], label=r"$\lambda_{risk,global}$")
        plt.ylim(-0.05, 1.05)
        plt.grid(True)
        plt.legend()
        plt.xlabel("time [s]")
        plt.ylabel(r"$\lambda_{risk}$")
        plt.title(r"Risk gate: $\lambda_{risk}=\rho_{obs}\eta_{pref}$")
        plt.tight_layout()
        savefig("08_1_risk_gate.png")
        plt.show()

    # ------------------------------------------------------------
    # 08-2. Adaptive obstacle influence weight
    # ------------------------------------------------------------
    if w_obs_log.size > 0:
        plt.figure(figsize=(8, 4))
        plt.plot(t, w_obs_log[:, 0], label=r"$w_{pref,L}$")
        plt.plot(t, w_obs_log[:, 1], label=r"$w_{pref,R}$")
        plt.plot(t, w_obs_log[:, 2], label=r"$w_{pref,global}$")
        plt.axhline(INFLUENCE_COST_MULT, linestyle="--", linewidth=1.5, label=r"fixed $C_{inf}$")
        plt.grid(True)
        plt.legend()
        plt.xlabel("time [s]")
        plt.ylabel(r"preferred-zone weight")
        plt.title(r"Preferred-zone weight")
        plt.tight_layout()
        savefig("08_2_risk_gated_influence_weight.png")
        plt.show()

    # ------------------------------------------------------------
    # 08-3. Effective preferred clearance D_pref
    # ------------------------------------------------------------
    if d_pref_log.size > 0:
        plt.figure(figsize=(8, 4))
        plt.plot(t, d_pref_log, label=r"D_pref")
        plt.axhline(D_SAFE, linestyle="-", linewidth=2.0, label=f"D_safe = {D_SAFE:.3f} m")
        plt.axhline(D_INFLUENCE, linestyle="--", linewidth=1.5, label=f"D_inf = {D_INFLUENCE:.3f} m")
        plt.grid(True)
        plt.legend()
        plt.xlabel("time [s]")
        plt.ylabel("distance [m]")
        plt.title(r"Effective preferred clearance distance D_pref")
        plt.tight_layout()
        savefig("08_3_effective_preferred_clearance.png")
        plt.show()

    # ------------------------------------------------------------
    # 08-3. Object stability: relative position and relative velocity errors
    # ------------------------------------------------------------
    if rel_err_log.size > 0:
        plt.figure(figsize=(8, 4))
        plt.plot(t, rel_err_log, label=r"$\|e_{rel}\|$")
        plt.plot(t, rel_vel_err_log, label=r"$\|\dot{e}_{rel}\|$")
        plt.grid(True)
        plt.legend()
        plt.xlabel("time [s]")
        plt.ylabel("norm")
        plt.title(r"Object stability: relative position and velocity errors")
        plt.tight_layout()
        savefig("08_3_object_relative_stability.png")
        plt.show()

    # ------------------------------------------------------------
    # 08-4. Force and torque smoothness indicators
    # ------------------------------------------------------------
    if force_delta_log.size > 0:
        plt.figure(figsize=(8, 4))
        plt.plot(t, force_delta_log, label=r"$\|\Delta f\|$")
        plt.plot(t, tau_delta_log, label=r"$\|\Delta\tau\|$")
        plt.grid(True)
        plt.legend()
        plt.xlabel("time [s]")
        plt.ylabel("norm")
        plt.title(r"Force and torque smoothness indicators")
        plt.tight_layout()
        savefig("08_4_force_tau_smoothness_indicators.png")
        plt.show()

    # ------------------------------------------------------------
    # 09. Mode schedule
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(t, logs["eta_cop"], label=r"$\eta_{cop}$")
    plt.plot(t, logs["eta_f"], label=r"$\eta_f$")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.title(r"Cooperative and force index schedule")
    plt.tight_layout()
    savefig("09_eta_schedule.png")
    plt.show()

    # ------------------------------------------------------------
    # 10. Force
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    axes_names = ["x", "y", "z"]
    for i in range(3):
        plt.plot(t, forceL[:, i], label=fr"$f_{{L,{axes_names[i]}}}$")
    for i in range(3):
        plt.plot(t, forceR[:, i], "--", label=fr"$f_{{R,{axes_names[i]}}}$")
    plt.axhline(0.0, linewidth=1.2, linestyle=":", label=r"$f=0$")
    plt.grid(True)
    plt.legend(ncol=2)
    plt.xlabel("time [s]")
    plt.ylabel("force [N]")
    plt.title(r"Virtual environment force $f=K_{env}(r_{env}-r)$")
    plt.tight_layout()
    savefig("10_force_components.png")
    plt.show()

    plt.figure(figsize=(8, 4))
    forceL_norm = np.linalg.norm(forceL, axis=1)
    forceR_norm = np.linalg.norm(forceR, axis=1)
    plt.plot(t, forceL_norm, label=r"$\|f_L\|$")
    plt.plot(t, forceR_norm, "--", label=r"$\|f_R\|$")
    plt.axhline(0.0, linewidth=1.2, linestyle=":", label=r"desired $\|f\|=0$")
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel("force norm [N]")
    plt.title(r"Force convergence toward zero")
    plt.tight_layout()
    savefig("10b_force_norm.png")
    plt.show()

    # ------------------------------------------------------------
    # 10c. Distance to reference and environment points
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    dL_ref = np.linalg.norm(rL - rL_ref.reshape(1, 3), axis=1)
    dR_ref = np.linalg.norm(rR - rR_ref.reshape(1, 3), axis=1)
    dL_env = np.linalg.norm(rL - rL_env.reshape(1, 3), axis=1)
    dR_env = np.linalg.norm(rR - rR_env.reshape(1, 3), axis=1)
    plt.plot(t, dL_ref, label=r"$\|r_L-r_{L,ref}\|$")
    plt.plot(t, dR_ref, "--", label=r"$\|r_R-r_{R,ref}\|$")
    plt.plot(t, dL_env, label=r"$\|r_L-r_{L,env}\|$")
    plt.plot(t, dR_env, "--", label=r"$\|r_R-r_{R,env}\|$")
    plt.grid(True)
    plt.legend(ncol=2)
    plt.xlabel("time [s]")
    plt.ylabel("distance [m]")
    plt.title(r"Distance to reference and environment positions")
    plt.tight_layout()
    savefig("10c_distance_to_reference_and_environment.png")
    plt.show()

    # ------------------------------------------------------------
    # 11. Torque
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    for i in range(14):
        plt.plot(t, tau[:, i], label=f"tau{i+1}")
    plt.grid(True)
    plt.legend(ncol=2)
    plt.xlabel("time [s]")
    plt.ylabel("torque [Nm]")
    plt.title("Dual Joint Torque")
    plt.tight_layout()
    savefig("11_tau.png")
    plt.show()

    # ------------------------------------------------------------
    # 12. Solver time
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(t, solve, label="solve time [s]")
    plt.grid(True)
    plt.legend()
    plt.xlabel("time [s]")
    plt.ylabel("solver time [s]")
    plt.title("Solver Time")
    plt.tight_layout()
    savefig("12_solver_time.png")
    plt.show()

    print("\n========== Final Summary ==========")
    print("final rL:", rL[-1], "ref:", rL_ref, "err:", np.linalg.norm(rL[-1] - rL_ref))
    print("final rR:", rR[-1], "ref:", rR_ref, "err:", np.linalg.norm(rR[-1] - rR_ref))
    print("min obstacle distance L [link4, link6, ee]:", np.min(distL, axis=0))
    print("min obstacle distance R [link4, link6, ee]:", np.min(distR, axis=0))
    print("min obstacle distance per arm:", float(np.min(minL)), float(np.min(minR)))
    print("max eta_obs [L, R, global]:", np.max(eta, axis=0))
    if risk_log.size > 0:
        print("max risk gate lambda_risk [L, R, global]:", np.max(risk_log, axis=0))
        if d_pref_log.size > 0:
            print("D_pref effective [min, max]:", float(np.min(d_pref_log)), float(np.max(d_pref_log)))
    if w_obs_log.size > 0:
        print("max preferred-zone w_pref [L, R, global]:", np.max(w_obs_log, axis=0))
    if rel_err_log.size > 0:
        print("max ||e_rel||:", float(np.max(rel_err_log)))
        print("max ||edot_rel||:", float(np.max(rel_vel_err_log)))
        print("max ||Delta force||:", float(np.max(force_delta_log)))
        print("max ||Delta tau indicator||:", float(np.max(tau_delta_log)))
    print("max |tau| per joint:", np.max(np.abs(tau), axis=0))
    print("solver status counts:", Counter(logs["status"]))

    # Save paper-useful scalar metrics for easy comparison across scenarios.
    if SAVE_PLOTS:
        metrics_path = os.path.join(plot_dir, "00_summary_metrics.txt")
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write(f"SCENARIO={SCRIPT_VERSION_NAME}\n")
            f.write(f"METHOD={METHOD}\n")
            f.write(f"USE_OBSTACLE_COST={USE_OBSTACLE_COST}\n")
            f.write(f"RHO_OBS={RHO_OBS}\n")
            f.write(f"RHO_OBJ={RHO_OBJ}\n")
            f.write(f"D_SAFE={D_SAFE}\n")
            f.write(f"D_INFLUENCE={D_INFLUENCE}\n")
            f.write(f"D_PREF_MIN={D_PREF_MIN}\n")
            f.write(f"D_PREF_MAX={D_PREF_MAX}\n")
            f.write(f"final_tracking_error_L={np.linalg.norm(rL[-1] - rL_ref):.6f}\n")
            f.write(f"final_tracking_error_R={np.linalg.norm(rR[-1] - rR_ref):.6f}\n")
            f.write(f"min_dist_L4={np.min(distL[:,0]):.6f}\n")
            f.write(f"min_dist_L6={np.min(distL[:,1]):.6f}\n")
            f.write(f"min_dist_Left_EE={np.min(distL[:,2]):.6f}\n")
            f.write(f"min_dist_left_arm={float(np.min(minL)):.6f}\n")
            f.write(f"min_dist_right_arm={float(np.min(minR)):.6f}\n")
            f.write(f"max_tracking_error_L={np.max(err[:,0]):.6f}\n")
            f.write(f"max_tracking_error_R={np.max(err[:,1]):.6f}\n")
            f.write(f"max_coop_error_L={np.max(err[:,2]):.6f}\n")
            f.write(f"max_coop_error_R={np.max(err[:,3]):.6f}\n")
            f.write(f"final_force_norm_L={np.linalg.norm(forceL[-1]):.6f}\n")
            f.write(f"final_force_norm_R={np.linalg.norm(forceR[-1]):.6f}\n")
            f.write(f"max_force_norm_L={np.max(np.linalg.norm(forceL, axis=1)):.6f}\n")
            f.write(f"max_force_norm_R={np.max(np.linalg.norm(forceR, axis=1)):.6f}\n")
            f.write(f"max_abs_tau={np.max(np.abs(tau)):.6f}\n")
            f.write(f"mean_solver_time={np.mean(solve[solve>=0]) if np.any(solve>=0) else -1:.6f}\n")
        print("[Saved]", metrics_path)

    print("===================================")



# ============================================================
# 5. Paper-feedback batch runner
# ============================================================
def _as_array_from_logs(result, key):
    return np.asarray(result["logs"].get(key, []), dtype=float)


def _selected_obstacle_distances(result):
    """Return distances requested for the paper figure.

    Columns:
        0: left arm Link 4
        1: right arm Link 6
        2: left arm End-effector
    """
    distL = _as_array_from_logs(result, "distL")
    distR = _as_array_from_logs(result, "distR")
    if distL.ndim != 2 or distR.ndim != 2 or distL.shape[1] < 3 or distR.shape[1] < 2:
        raise RuntimeError("Distance logs are incomplete. Check distL/distR logging.")
    return np.column_stack([distL[:, 0], distR[:, 1], distL[:, 2]])


def _compute_metric_row(result, scenario_key, scenario_name, method_label):
    logs = result["logs"]
    t = _as_array_from_logs(result, "time")
    rL = _as_array_from_logs(result, "rL")
    rR = _as_array_from_logs(result, "rR")
    err = _as_array_from_logs(result, "err")
    tau = _as_array_from_logs(result, "tau")
    solve = _as_array_from_logs(result, "solve_time")
    dsel = _selected_obstacle_distances(result)
    dmin_sel = float(np.min(dsel))
    D_safe = float(result["D_SAFE"])
    D_inf = float(result["D_INFLUENCE"])
    d_pref_log = _as_array_from_logs(result, "d_pref")
    if d_pref_log.size > 0:
        D_pref_eff = float(np.nanmax(d_pref_log))
    else:
        D_pref_eff = float(result.get("D_PREF_MAX", D_inf))
    row = {
        "scenario_key": scenario_key,
        "scenario": scenario_name,
        "method": method_label,
        "rho_obs": float(result.get("RHO_OBS", np.nan)),
        "rho_obj": float(result.get("RHO_OBJ", np.nan)),
        "eta_cop": float(result.get("ETA_COP_FORCE", np.nan)),
        "eta_f": float(result.get("ETA_F_FORCE", np.nan)),
        "D_safe_m": D_safe,
        "D_pref_eff_m": D_pref_eff,
        "D_influence_m": D_inf,
        "min_selected_distance_m": dmin_sel,
        "min_left_link4_m": float(np.min(dsel[:, 0])),
        "min_right_link6_m": float(np.min(dsel[:, 1])),
        "min_left_ee_m": float(np.min(dsel[:, 2])),
        "safe_zone_violation_depth_m": max(0.0, D_safe - dmin_sel),
        "preferred_zone_violation_depth_m": max(0.0, D_pref_eff - dmin_sel),
        "influence_zone_penetration_m": max(0.0, D_inf - dmin_sel),
        "safe_margin_m": dmin_sel - D_safe,
        "final_tracking_error_L_m": float(np.linalg.norm(rL[-1] - result["rL_ref"])) if rL.size else np.nan,
        "final_tracking_error_R_m": float(np.linalg.norm(rR[-1] - result["rR_ref"])) if rR.size else np.nan,
        "max_coop_error_L_m": float(np.max(err[:, 2])) if err.ndim == 2 and err.shape[1] > 2 else np.nan,
        "max_coop_error_R_m": float(np.max(err[:, 3])) if err.ndim == 2 and err.shape[1] > 3 else np.nan,
        "max_abs_tau_Nm": float(np.max(np.abs(tau))) if tau.size else np.nan,
        "mean_solver_time_s": float(np.mean(solve[solve >= 0])) if np.any(solve >= 0) else np.nan,
        "simulation_time_s": float(t[-1]) if t.size else np.nan,
    }
    return row


def _write_quantitative_tables(rows, output_root):
    os.makedirs(output_root, exist_ok=True)
    csv_path = os.path.join(output_root, "paper_quantitative_summary.csv")
    md_path = os.path.join(output_root, "paper_quantitative_summary.md")
    if not rows:
        return None, None
    columns = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            vals = []
            for c in columns:
                v = row[c]
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v).replace(",", ";"))
            f.write(",".join(vals) + "\n")

    # Improvement table: compare Proposed vs Baseline inside each scenario.
    grouped = {}
    for r in rows:
        grouped.setdefault(r["scenario_key"], {})[r["method"]] = r
    improvement_rows = []
    for key, g in grouped.items():
        if BASELINE_WITHOUT_OBSTACLE_COST_LABEL in g and PROPOSED_WITH_OBSTACLE_COST_LABEL in g:
            b = g[BASELINE_WITHOUT_OBSTACLE_COST_LABEL]
            p = g[PROPOSED_WITH_OBSTACLE_COST_LABEL]
            def reduction(base, prop):
                if abs(base) < 1e-12:
                    return 0.0 if abs(prop) < 1e-12 else np.nan
                return 100.0 * (base - prop) / base
            improvement_rows.append({
                "scenario_key": key,
                "scenario": p["scenario"],
                "min_clearance_gain_m": p["min_selected_distance_m"] - b["min_selected_distance_m"],
                "safe_violation_reduction_percent": reduction(b["safe_zone_violation_depth_m"], p["safe_zone_violation_depth_m"]),
                "preferred_violation_reduction_percent": reduction(b["preferred_zone_violation_depth_m"], p["preferred_zone_violation_depth_m"]),
                "influence_penetration_reduction_percent": reduction(b["influence_zone_penetration_m"], p["influence_zone_penetration_m"]),
                "proposed_safe_margin_m": p["safe_margin_m"],
            })
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Quantitative comparison table\n\n")
        f.write("## Raw safety/clearance metrics\n\n")
        f.write("| Scenario | Method | min selected distance [m] | safe violation [m] | preferred violation [m] | influence penetration [m] | safe margin [m] | final err L/R [m] | max coop err L/R [m] |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['scenario']} | {r['method']} | {r['min_selected_distance_m']:.4f} | "
                f"{r['safe_zone_violation_depth_m']:.4f} | {r['preferred_zone_violation_depth_m']:.4f} | "
                f"{r['influence_zone_penetration_m']:.4f} | {r['safe_margin_m']:.4f} | "
                f"{r['final_tracking_error_L_m']:.4f}/{r['final_tracking_error_R_m']:.4f} | "
                f"{r['max_coop_error_L_m']:.4f}/{r['max_coop_error_R_m']:.4f} |\n"
            )
        f.write("\n## Proposed improvement over baseline\n\n")
        f.write("| Scenario | min clearance gain [m] | safe violation reduction [%] | preferred violation reduction [%] | influence penetration reduction [%] | proposed safe margin [m] |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for r in improvement_rows:
            def fmt(v):
                return "N/A" if (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"
            f.write(
                f"| {r['scenario']} | {r['min_clearance_gain_m']:.4f} | "
                f"{fmt(r['safe_violation_reduction_percent'])} | {fmt(r['preferred_violation_reduction_percent'])} | "
                f"{fmt(r['influence_penetration_reduction_percent'])} | {r['proposed_safe_margin_m']:.4f} |\n"
            )
    print("[Saved]", csv_path)
    print("[Saved]", md_path)
    return csv_path, md_path


def _draw_sphere_colored(ax, center, radius, color, alpha=0.10, label=None, wire=False, linestyle="-"):
    center = np.asarray(center, dtype=float)
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 18)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    if wire:
        ax.plot_wireframe(x, y, z, color=color, linewidth=0.45, alpha=0.75, linestyle=linestyle)
    else:
        ax.plot_surface(x, y, z, color=color, linewidth=0.0, alpha=alpha, shade=False)
    if label is not None:
        ax.scatter([], [], [], color=color, label=label)


def plot_paper_feedback_pair(proposed, baseline, scenario_key, output_root):
    import matplotlib.lines as mlines
    scenario_name = PAPER_SCENARIO_DISPLAY_NAMES.get(scenario_key, scenario_key)
    scenario_dir = os.path.join(output_root, scenario_key)
    os.makedirs(scenario_dir, exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 9,
        "mathtext.fontset": "stix",
        "font.family": "DejaVu Sans",
        "lines.linewidth": 1.6,
    })

    t_p = _as_array_from_logs(proposed, "time")
    rLp = _as_array_from_logs(proposed, "rL")
    rRp = _as_array_from_logs(proposed, "rR")
    t_b = _as_array_from_logs(baseline, "time")
    rLb = _as_array_from_logs(baseline, "rL")
    rRb = _as_array_from_logs(baseline, "rR")
    p_obs = proposed["p_obs"]
    D_safe = float(proposed["D_SAFE"])
    D_inf = float(proposed["D_INFLUENCE"])
    d_pref_log = _as_array_from_logs(proposed, "d_pref")
    D_pref = float(np.nanmax(d_pref_log)) if d_pref_log.size else float(proposed.get("D_PREF_MAX", D_inf))

    # ------------------------------------------------------------
    # Figure 01: 3D trajectory with baseline overlay
    # ------------------------------------------------------------
    fig = plt.figure(figsize=(8.2, 6.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(rLp[:, 0], rLp[:, 1], rLp[:, 2], color="tab:blue", linewidth=1.8, label="Proposed left EE")
    ax.plot(rRp[:, 0], rRp[:, 1], rRp[:, 2], color="tab:green", linewidth=1.8, label="Proposed right EE")
    ax.plot(rLb[:, 0], rLb[:, 1], rLb[:, 2], color="tab:blue", linewidth=1.0, linestyle=":", label="Baseline left EE")
    ax.plot(rRb[:, 0], rRb[:, 1], rRb[:, 2], color="tab:green", linewidth=1.0, linestyle=":", label="Baseline right EE")
    ax.scatter([proposed["rL_init"][0], proposed["rR_init"][0]],
               [proposed["rL_init"][1], proposed["rR_init"][1]],
               [proposed["rL_init"][2], proposed["rR_init"][2]],
               s=55, marker="s", color="black", label="Start")
    ax.scatter([proposed["rL_ref"][0], proposed["rR_ref"][0]],
               [proposed["rL_ref"][1], proposed["rR_ref"][1]],
               [proposed["rL_ref"][2], proposed["rR_ref"][2]],
               s=60, marker="o", color="tab:orange", label="Target")
    ax.scatter(*p_obs, s=70, color="red", label="Obstacle")
    _draw_sphere_colored(ax, p_obs, D_inf, color="orange", alpha=0.055, label=r"$D_{\mathrm{inf}}$")
    _draw_sphere_colored(ax, p_obs, D_safe, color="red", alpha=0.18, label=r"$D_{\mathrm{safe}}$")
    _draw_sphere_colored(ax, p_obs, D_pref, color="tab:blue", alpha=0.10, label=r"$D_{\mathrm{pref}}$", wire=True, linestyle="--")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(scenario_name)
    set_axes_equal_3d(ax)
    ax.legend(loc="best")
    plt.tight_layout()
    fig_path = os.path.join(scenario_dir, "01_3d_trajectory_with_baseline_overlay.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[Saved]", fig_path)

    # ------------------------------------------------------------
    # Figure 06: selected point distance with baseline overlay
    # ------------------------------------------------------------
    d_p = _selected_obstacle_distances(proposed)
    d_b = _selected_obstacle_distances(baseline)
    labels = ["Left arm Link 4", "Right arm Link 6", "Left arm End-effector"]
    colors = ["tab:blue", "tab:green", "tab:purple"]
    fig = plt.figure(figsize=(9.2, 4.6))
    ax = plt.gca()
    for i, (lab, col) in enumerate(zip(labels, colors)):
        ax.plot(t_p, d_p[:, i], color=col, linewidth=1.7, label=lab)
        ax.plot(t_b, d_b[:, i], color=col, linewidth=0.95, linestyle=":")
    ax.axhline(D_safe, color="red", linewidth=1.25, linestyle="-", label=r"$D_{\mathrm{safe}}$")
    ax.axhline(D_pref, color="tab:blue", linewidth=1.25, linestyle="--", label=r"$D_{\mathrm{pref}}$")
    ax.axhline(D_inf, color="orange", linewidth=1.25, linestyle="-.", label=r"$D_{\mathrm{inf}}$")
    ax.axhspan(0.0, D_safe, color="red", alpha=0.055)
    ax.axhspan(D_safe, D_inf, color="orange", alpha=0.045)
    baseline_proxy = mlines.Line2D([], [], color="black", linestyle=":", linewidth=1.0,
                                   label="Baseline trajectory")
    handles, leg_labels = ax.get_legend_handles_labels()
    handles.append(baseline_proxy)
    ax.legend(handles=handles, ncol=2, loc="best")
    ax.grid(True, linewidth=0.6, alpha=0.65)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("distance to obstacle center [m]")
    ax.set_title("Distance from obstacle to selected robot points")
    plt.tight_layout()
    fig_path = os.path.join(scenario_dir, "06_obstacle_distances_with_baseline_overlay.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[Saved]", fig_path)


def _run_one_case_for_paper(scenario_key, baseline=False):
    global RUN_VIEWER, PLOT_AFTER_SIM, SAVE_PLOTS, USE_OBSTACLE_COST, METHOD, SCRIPT_VERSION_NAME
    apply_paper_scenario(scenario_key)
    # Original paper-style comparison: keep the same eta_cop/eta_f and geometry,
    # but remove the newly introduced obstacle avoidance index/cost.
    if baseline:
        USE_OBSTACLE_COST = False
        METHOD = "BASELINE_NO_OBSTACLE_INDEX"
        SCRIPT_VERSION_NAME = f"paper_{scenario_key}_baseline_without_obstacle_index"
        sync_obstacle_zone_parameters()
    else:
        SCRIPT_VERSION_NAME = f"paper_{scenario_key}_proposed_with_obstacle_index"
        sync_obstacle_zone_parameters()
    old_run_viewer = RUN_VIEWER
    old_plot_after = PLOT_AFTER_SIM
    old_save_plots = SAVE_PLOTS
    RUN_VIEWER = RUN_VIEWER_IN_BATCH
    PLOT_AFTER_SIM = False
    SAVE_PLOTS = False
    try:
        return run_simulation_once()
    finally:
        RUN_VIEWER = old_run_viewer
        PLOT_AFTER_SIM = old_plot_after
        SAVE_PLOTS = old_save_plots


def paper_feedback_batch_main():
    if not PAPER_FEEDBACK_BATCH_MODE:
        return run_simulation_once()
    output_root = os.path.join(ROBOTIC_ARM_DIR, "NMPCC_OBS", PAPER_COMPARISON_ROOT)
    os.makedirs(output_root, exist_ok=True)
    all_rows = []
    print("\n========== PAPER FEEDBACK BATCH START ==========")
    print("Run order:", PAPER_SCENARIO_RUN_ORDER)
    print("Output root:", output_root)
    print("================================================\n")
    for scenario_key in PAPER_SCENARIO_RUN_ORDER:
        scenario_name = PAPER_SCENARIO_DISPLAY_NAMES.get(scenario_key, scenario_key)
        print(f"\n########## {scenario_name} | baseline ##########")
        baseline_result = _run_one_case_for_paper(scenario_key, baseline=True)
        print(f"\n########## {scenario_name} | proposed ##########")
        proposed_result = _run_one_case_for_paper(scenario_key, baseline=False)
        plot_paper_feedback_pair(proposed_result, baseline_result, scenario_key, output_root)
        all_rows.append(_compute_metric_row(baseline_result, scenario_key, scenario_name, BASELINE_WITHOUT_OBSTACLE_COST_LABEL))
        all_rows.append(_compute_metric_row(proposed_result, scenario_key, scenario_name, PROPOSED_WITH_OBSTACLE_COST_LABEL))
    csv_path, md_path = _write_quantitative_tables(all_rows, output_root)
    print("\n========== PAPER FEEDBACK BATCH DONE ==========")
    print("Figures per scenario: 01_3d_trajectory_with_baseline_overlay.png, 06_obstacle_distances_with_baseline_overlay.png")
    print("Quantitative tables:", csv_path, md_path)
    print("==============================================\n")


if __name__ == "__main__":
    paper_feedback_batch_main()
