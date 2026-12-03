"""STEP3 솔버와 논문용 위험 적응 ablation.

``held_current``는 기존 V3처럼 현재 위험으로 계산한 선호거리를 한 solve 동안
고정한다. ``horizon``은 후보 로봇 상태와 장애물 예측열을 이용해 각 k에서
Rd/Rv/RTTC와 Dpref를 다시 계산한다.
"""
import time
import numpy as np
import casadi as ca
from config import *
from core_nmpcc_equations import (
    arm_cost_ca,
    arm_cost_held_ca,
    arm_diagnostics_np,
    mult_error_dual_ca,
    mult_error_np,
    pass_behind_cost_ca,
)

def linear_point_ca(q, q_lin, p0, J0):
    """현재 관절상태 주변에서 대표점 위치를 1차 Jacobian 모델로 근사한다."""
    return p0 + J0 @ (q - q_lin)


class DualMirrorCoopForceObsNMPCC:
    """양팔 torque-level NMPCC 문제를 생성하고 반복적으로 푸는 제어기.

    상태는 ``[qL, qdotL, qR, qdotR]`` 28차원, 입력은 양팔 관절토크
    14차원이다. 로봇 대표점은 매 solve 시점 Jacobian으로 국소 선형화하고,
    장애물 위치/속도는 N+1개 미래 표본을 외부 파라미터로 받는다.
    """

    def __init__(self, N=MPC_N, dt=MPC_DT, dynamic=DYNAMIC_DISTANCE_ENABLED,
                 surface_geometry=False, obstacle_radius=0.0,
                 robot_point_radii=(0.0, 0.0, 0.0),
                 risk_weights=(M_DISTANCE, M_VELOCITY, M_TTC),
                 preference_mode="held_current",
                 uncertainty_growth_mps=0.0,
                 pass_behind_enabled=USE_PASS_BEHIND_COST,
                 pass_behind_weight=PASS_BEHIND_WEIGHT,
                 pass_behind_margin=PASS_BEHIND_MARGIN):
        """예측길이, 거리정의, 위험정책 및 방향회피 옵션을 검증해 solver를 만든다."""
        # dynamic=False는 같은 비용/같은 기준거리로 동적 여유거리만 끄는 비교입니다.
        self.dynamic = bool(dynamic)
        self.surface_geometry = bool(surface_geometry)
        self.obstacle_radius = float(obstacle_radius)
        self.robot_point_radii = tuple(float(x) for x in robot_point_radii)
        self.risk_weights = tuple(float(x) for x in risk_weights)
        self.preference_mode = str(preference_mode)
        self.uncertainty_growth_mps = float(uncertainty_growth_mps)
        self.pass_behind_enabled = bool(pass_behind_enabled)
        self.pass_behind_weight = float(pass_behind_weight)
        self.pass_behind_margin = float(pass_behind_margin)
        if len(self.robot_point_radii) != 3:
            raise ValueError('robot_point_radii must be (link4, link6, hand)')
        if len(self.risk_weights) != 3 or min(self.risk_weights) < 0:
            raise ValueError('risk_weights must be three nonnegative distances')
        if self.preference_mode not in {"static", "held_current", "horizon"}:
            raise ValueError('preference_mode must be static, held_current, or horizon')
        if self.uncertainty_growth_mps < 0:
            raise ValueError('uncertainty_growth_mps must be nonnegative')
        if self.pass_behind_weight < 0 or self.pass_behind_margin < 0:
            raise ValueError('pass-behind weight and margin must be nonnegative')
        if not self.dynamic:
            self.preference_mode = "static"
        self.combined_radii = tuple(
            self.obstacle_radius + r for r in self.robot_point_radii
        ) if self.surface_geometry else (0.0, 0.0, 0.0)
        self.last_diagnostics = None
        self.last_costs = None
        self.last_preference = None
        self.last_iterations = None
        self.last_violation = None
        self.last_objective = None
        self.last_cost_shares = None
        if N < 1 or dt <= 0:
            raise ValueError("N>=1, dt>0 required")
        self.N = int(N); self.dt = float(dt); self.nx = 28; self.nu = 14
        self.last_solution = None
        self.last_lam_x = None
        self.last_lam_g = None
        print("[Solver Build] actual dual mirror coop/force/obs NMPCC build start", flush=True)
        self._build_solver()
        print("[Solver Build] done", flush=True)

    def combined_radii_at(self, stage: int):
        """물리 반경에 horizon 예측 불확실성 여유를 더한다."""
        margin = self.uncertainty_growth_mps * self.dt * int(stage)
        return tuple(radius + margin for radius in self.combined_radii)

    def _build_solver(self):
        """CasADi 상태/입력/파라미터, 목적함수와 제약을 한 번만 구성한다."""
        nx, nu, N, dt = self.nx, self.nu, self.N, self.dt
        X = ca.SX.sym("X", nx, N + 1)
        U = ca.SX.sym("U", nu, N)
        # 팔별 N+1 stage 선호거리 schedule을 외부에서 계산해 전달한다.
        # M1~M4는 같은 현재값을 반복하고, M5는 이전 예측궤적으로 stage별 갱신한다.
        # 위험도 max/clip/TTC를 NLP 미분경로에서 분리해 M5 수렴성을 확보한다.
        P_DIM = 353 + 8 * N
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
        p_obs_horizon = ca.reshape(P[idx:idx+3*(N+1)], 3, N+1); idx += 3*(N+1)
        v_obs_horizon = ca.reshape(P[idx:idx+3*(N+1)], 3, N+1); idx += 3*(N+1)
        d_RL_ref = P[idx:idx+3]; idx += 3
        d_LR_ref = P[idx:idx+3]; idx += 3
        eta_cop = P[idx]; idx += 1
        eta_f = P[idx]; idx += 1
        obs_weight = P[idx]; idx += 1
        # 이전 실제 입력/힘: 첫 prediction step에서 Delta tau, Delta f cost 계산에 사용
        # tau_prev = 직전 MuJoCo step에서 실제로 적용한 dual-arm torque [14]
        # fL_prev, fR_prev = 현재 solve 시점의 virtual force [3], [3]
        # 따라서 k=0의 Delta f는 현재 상태 일치 시 0입니다 (시간 미분 아님).
        tau_prev = P[idx:idx+14]; idx += 14
        fL_prev = P[idx:idx+3]; idx += 3
        fR_prev = P[idx:idx+3]; idx += 3
        ML = ca.reshape(P[idx:idx+49], 7, 7); idx += 49
        MR = ca.reshape(P[idx:idx+49], 7, 7); idx += 49
        biasL = P[idx:idx+7]; idx += 7
        biasR = P[idx:idx+7]; idx += 7
        def unpack():
            """P 벡터에서 대표점 위치 3개와 3x7 Jacobian을 순서대로 꺼낸다."""
            nonlocal idx
            p = P[idx:idx+3]; idx += 3
            J = ca.reshape(P[idx:idx+21], 3, 7); idx += 21
            return p, J
        pL4_0, JL4_0 = unpack(); pL6_0, JL6_0 = unpack(); pLh_0, JLh_0 = unpack()
        pR4_0, JR4_0 = unpack(); pR6_0, JR6_0 = unpack(); pRh_0, JRh_0 = unpack()
        preference_schedule = ca.reshape(P[idx:idx+2*(N+1)], 2, N+1)
        idx += 2*(N+1)
        if idx != P_DIM: raise RuntimeError((idx, P_DIM))
        Ru = ca.DM(R_TAU); Kenv = ca.DM(K_ENV)
        # 항별 합을 별도로 남겨 최적해에서 실제 기여도를 확인합니다.
        names = ("task", "qdot", "torque", "error_rate", "relative_position",
                 "relative_velocity", "torque_delta", "force", "force_delta",
                 "obstacle", "direction_bias", "terminal_task", "terminal_relative",
                 "terminal_obstacle", "terminal_direction_bias")
        costs = {name: 0.0 for name in names}
        horizon_diagnostics = []  # 각 k 열에 왼팔 8개 + 오른팔 8개 지표
        g = []; lbg = []; ubg = []
        g.append(X[:, 0] - x0); lbg += [0.0]*nx; ubg += [0.0]*nx
        EprevL = None; EprevR = None
        for k in range(N):
            xk = X[:, k]; uk = U[:, k]; xnext = X[:, k+1]
            p_obs_k = p_obs_horizon[:, k]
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
            # [핵심 변경] q_k와 qdot_k는 최적화 후보입니다.
            # p_robot,k = p0 + J0(q_k-q_now), v_robot,k = J0 qdot_k.
            # 장애물 p_obs,k와 v_obs,k만 외부에서 알려줍니다.
            v_obs_k = v_obs_horizon[:, k]
            radii_k = self.combined_radii_at(k)
            pointsL, velocitiesL = [pL4,pL6,rL], [JL4_0@qLd, JL6_0@qLd, JLh_0@qLd]
            pointsR, velocitiesR = [pR4,pR6,rR], [JR4_0@qRd, JR6_0@qRd, JRh_0@qRd]
            JobsL, diagL = arm_cost_held_ca(pointsL, velocitiesL, p_obs_k, v_obs_k,
                eta_f, preference_schedule[0,k], self.dynamic, radii_k, self.risk_weights)
            JobsR, diagR = arm_cost_held_ca(pointsR, velocitiesR, p_obs_k, v_obs_k,
                eta_f, preference_schedule[1,k], self.dynamic, radii_k, self.risk_weights)
            pass_cost = 0.0
            if self.pass_behind_enabled:
                pass_cost = self.pass_behind_weight * (
                    pass_behind_cost_ca(pointsL, p_obs_k, v_obs_k, radii_k, self.pass_behind_margin)
                    + pass_behind_cost_ca(pointsR, p_obs_k, v_obs_k, radii_k, self.pass_behind_margin))
            horizon_diagnostics.append(ca.vertcat(diagL,diagR))

            if USE_HARD_SAFETY_CONSTRAINT:
                all_points = [pL4, pL6, rL, pR4, pR6, rR]
                all_radii = radii_k + radii_k
                for pp, radius in zip(all_points, all_radii):
                    g.append(ca.sumsqr(pp - p_obs_k) - (D_SAFE + radius)**2)
                    lbg.append(0.0); ubg.append(np.inf)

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
            costs["task"] += W_E * (ca.dot(EL, EL) + ca.dot(ER, ER))
            costs["qdot"] += W_QDOT * (ca.dot(qLd, qLd) + ca.dot(qRd, qRd))
            costs["torque"] += ca.mtimes([uk.T, Ru, uk])

            if EprevL is not None:
                costs["error_rate"] += W_EDOT * (ca.dot((EL-EprevL)/dt, (EL-EprevL)/dt) + ca.dot((ER-EprevR)/dt, (ER-EprevR)/dt))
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
                costs["relative_position"] += W_REL * (1.0 + A_REL * eta_cop) * obj_gain * ca.dot(e_rel, e_rel)
                costs["relative_velocity"] += W_VREL * (1.0 + A_VREL * eta_cop) * obj_gain * ca.dot(edot_rel, edot_rel)

            # ------------------------------------------------------------
            # [3단계] Force-aware smooth torque change cost
            # ------------------------------------------------------------
            # 기존 토크 변화 비용은 유지하되 위험도 beta 연결은 제거했습니다.
            # eta_f, rho_obj에 대한 배율만 남습니다. 장애물 w와는 다른 비용입니다.
            # k=0은 직전 실제 tau_prev와 비교, k>0은 prediction 내부 U[k-1]와 비교.
            if USE_FORCE_SMOOTH_TORQUE_DELTA_COST:
                uk_prev = tau_prev if k == 0 else U[:, k-1]
                du = uk - uk_prev
                smooth_gain = (1.0 + A_TAU * eta_f) * (1.0 + A_OBJ_TAU * RHO_OBJ)
                costs["torque_delta"] += W_DTAU * smooth_gain * ca.dot(du, du)

            # ------------------------------------------------------------
            # [4단계] Force stability and force-rate cost
            # ------------------------------------------------------------
            # eta_f가 커질수록 f가 f_ref 근처에 머물고, Delta f가 작아지도록 함.
            if USE_FORCE_STABILITY_COST:
                force_gain = (1.0 + A_FORCE_STABLE * eta_f) * (1.0 + A_OBJ_STABILITY * RHO_OBJ)
                costs["force"] += W_FORCE_STABLE * force_gain * (ca.dot(fL - fL_ref, fL - fL_ref) + ca.dot(fR - fR_ref, fR - fR_ref))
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
                costs["force_delta"] += W_DFORCE * force_gain * (ca.dot(dfL, dfL) + ca.dot(dfR, dfR))

            if USE_OBSTACLE_COST:
                costs["obstacle"] += obs_weight * (JobsL + JobsR)
                costs["direction_bias"] += obs_weight * pass_cost
        # Terminal cost
        qL = X[0:7, N]; qR = X[14:21, N]
        pL4 = linear_point_ca(qL, qL_lin, pL4_0, JL4_0); pL6 = linear_point_ca(qL, qL_lin, pL6_0, JL6_0); rL = linear_point_ca(qL, qL_lin, pLh_0, JLh_0)
        pR4 = linear_point_ca(qR, qR_lin, pR4_0, JR4_0); pR6 = linear_point_ca(qR, qR_lin, pR6_0, JR6_0); rR = linear_point_ca(qR, qR_lin, pRh_0, JRh_0)
        fL = Kenv @ (rL_env - rL) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
        fR = Kenv @ (rR_env - rR) if USE_ENV_FORCE_IN_MPC else ca.SX.zeros(3)
        ENL, *_ = mult_error_dual_ca(rL, rR, rL_ref, d_RL_ref, fL, fL_ref, eta_cop, eta_f)
        ENR, *_ = mult_error_dual_ca(rR, rL, rR_ref, d_LR_ref, fR, fR_ref, eta_cop, eta_f)
        p_obs_N = p_obs_horizon[:, N]
        # terminal에서도 현재 solve에서 고정한 팔별 선호거리를 사용합니다.
        # terminal에 정적 거리나 현재 장애물 위치를 쓰는 누락을 방지합니다.
        qLd, qRd = X[7:14,N], X[21:28,N]
        v_obs_N = v_obs_horizon[:,N]
        radii_N = self.combined_radii_at(N)
        pointsLN, velocitiesLN = [pL4,pL6,rL], [JL4_0@qLd, JL6_0@qLd, JLh_0@qLd]
        pointsRN, velocitiesRN = [pR4,pR6,rR], [JR4_0@qRd, JR6_0@qRd, JRh_0@qRd]
        JobsLN, diagLN = arm_cost_held_ca(pointsLN, velocitiesLN,p_obs_N,v_obs_N,
            eta_f,preference_schedule[0,N],self.dynamic,radii_N,self.risk_weights)
        JobsRN, diagRN = arm_cost_held_ca(pointsRN, velocitiesRN,p_obs_N,v_obs_N,
            eta_f,preference_schedule[1,N],self.dynamic,radii_N,self.risk_weights)
        terminal_pass_cost = 0.0
        if self.pass_behind_enabled:
            terminal_pass_cost = self.pass_behind_weight * (
                pass_behind_cost_ca(pointsLN, p_obs_N, v_obs_N, radii_N, self.pass_behind_margin)
                + pass_behind_cost_ca(pointsRN, p_obs_N, v_obs_N, radii_N, self.pass_behind_margin))
        horizon_diagnostics.append(ca.vertcat(diagLN,diagRN))
        if USE_HARD_SAFETY_CONSTRAINT:
            all_points = [pL4,pL6,rL,pR4,pR6,rR]
            all_radii = radii_N + radii_N
            for pp, radius in zip(all_points, all_radii):
                g.append(ca.sumsqr(pp-p_obs_N)-(D_SAFE+radius)**2)
                lbg.append(0.); ubg.append(np.inf)

        costs["terminal_task"] += W_TERMINAL * W_E * (ca.dot(ENL, ENL) + ca.dot(ENR, ENR))

        # Terminal에서도 상대거리 안정성을 약하게 반영
        if USE_RELATIVE_OBJECT_STABILITY_COST:
            e_rel_N = (rR - rL) - d_RL_ref
            costs["terminal_relative"] += W_TERMINAL * TERMINAL_RELATIVE_SCALE * W_REL * (1.0 + A_REL * eta_cop) * (1.0 + A_OBJ_STABILITY * RHO_OBJ) * ca.dot(e_rel_N, e_rel_N)

        if USE_OBSTACLE_COST:
            costs["terminal_obstacle"] += W_TERMINAL * obs_weight * (JobsLN + JobsRN)
            costs["terminal_direction_bias"] += W_TERMINAL * obs_weight * terminal_pass_cost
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
        obj = sum(costs.values())
        self.cost_names = names
        self.evaluate = ca.Function("evaluate_solution", [opt_vars,P],
            [obj, ca.vertcat(*g), ca.horzcat(*horizon_diagnostics),
             ca.vertcat(*[costs[name] for name in names])])
        nlp = {"x": opt_vars, "f": obj, "g": ca.vertcat(*g), "p": P}
        # 기존 STEP2와 같은 정확한 Hessian 계산을 유지합니다.
        # adaptive barrier 전략은 실제 첫 입력과 합성 접근 조건에서 수렴성을 개선했습니다.
        # 성공/유한성/제약 검사와 최대 반복 수는 완화하지 않습니다.
        opts = {
            "ipopt.mu_strategy": "adaptive",
            "ipopt.warm_start_init_point": "yes",
            "ipopt.warm_start_bound_push": IPOPT_WARM_START_BOUND_PUSH,
            "ipopt.warm_start_mult_bound_push": IPOPT_WARM_START_MULT_BOUND_PUSH,
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": IPOPT_MAX_ITER,
            "ipopt.tol": IPOPT_TOL,
            "ipopt.acceptable_tol": IPOPT_ACCEPTABLE_TOL,
        }
        self.solver = ca.nlpsol("dual_mirror_coop_force_obs_nmpcc", "ipopt", nlp, opts)
        self.lbx = lbx; self.ubx = ubx; self.lbg = np.array(lbg); self.ubg = np.array(ubg)
        self.nX = nX; self.P_DIM = P_DIM

    def make_guess(self, xcur, biasL, biasR):
        """첫 solve용 초기추정: 상태는 현재값, 토크는 중력/바이어스 값으로 채운다."""
        Xg = np.tile(xcur.reshape(self.nx, 1), (1, self.N+1))
        Ug = np.tile(np.r_[biasL, biasR].reshape(self.nu, 1), (1, self.N))
        return np.r_[Xg.reshape(-1, order="F"), Ug.reshape(-1, order="F")]

    def current_preference(self, prm):
        """현재 측정 상태로만 팔별 Dpref 계산. NLP의 X/U와 독립인 숫자 2개.

        k=0의 장애물 위치/속도와 현재 대표점/J*qdot를 사용합니다.
        다음 solve 때 새로 갱신하므로 시간에 따라 변하지만,
        한 solve의 모든 stage/terminal에서는 고정합니다.
        """
        x=np.asarray(prm['x_current'],dtype=float)
        result=[]
        for arm,qd in [('L',x[7:14]),('R',x[21:28])]:
            points=[prm['p'+arm+j] for j in ['4','6','h']]
            velocities=[prm['J'+arm+j]@qd for j in ['4','6','h']]
            diag=arm_diagnostics_np(points,velocities,prm['p_obs_horizon'][:,0],
                                   prm['v_obs_horizon'][:,0],prm['eta_f'],self.dynamic,
                                   self.combined_radii,self.risk_weights)
            result.append(diag[6])
        return np.asarray(result)

    def preference_schedule(self, prm):
        """팔별 N+1 선호거리 schedule을 수치적으로 계산한다.

        M1~M4는 현재 측정 위험에서 얻은 값 2개를 모든 stage에 반복한다.
        M5는 이전 최적 예측상태를 한 stage 앞으로 이동시킨 뒤 각 stage의
        로봇 대표점/속도와 장애물 예측으로 D_pref를 다시 계산한다. 첫 solve는
        현재 로봇 상태를 horizon 전체에 반복한다. schedule은 다음 NLP 안에서
        고정되며 매 receding-horizon solve마다 다시 갱신된다.
        """
        current = np.asarray(prm['x_current'], dtype=float)
        if self.preference_mode != "horizon":
            return np.repeat(self.current_preference(prm)[:,None], self.N+1, axis=1)
        if self.last_solution is None:
            states = np.repeat(current[:,None], self.N+1, axis=1)
        else:
            previous = self.last_solution[:self.nX].reshape(
                (self.nx,self.N+1), order='F')
            states = np.column_stack([current, previous[:,2:], previous[:,-1]])
        schedule = np.empty((2,self.N+1), dtype=float)
        for stage in range(self.N+1):
            radii = self.combined_radii_at(stage)
            for row,(arm,q_slice,qd_slice) in enumerate((
                    ('L',slice(0,7),slice(7,14)),
                    ('R',slice(14,21),slice(21,28)))):
                q = states[q_slice,stage]; qd = states[qd_slice,stage]
                points = [np.asarray(prm['p'+arm+j])
                          + np.asarray(prm['J'+arm+j]) @ (q-np.asarray(prm['q'+arm+'_lin']))
                          for j in ('4','6','h')]
                velocities = [np.asarray(prm['J'+arm+j]) @ qd for j in ('4','6','h')]
                diag = arm_diagnostics_np(
                    points, velocities, prm['p_obs_horizon'][:,stage],
                    prm['v_obs_horizon'][:,stage], prm['eta_f'], self.dynamic,
                    radii, self.risk_weights)
                schedule[row,stage] = diag[6]
        return schedule

    def pack_parameters(self, prm):
        """P 입력 순서를 한 곳에서 정의합니다. 위치/속도는 (3,N+1) 배열입니다."""
        for key in ("p_obs_horizon","v_obs_horizon"):
            if np.shape(prm[key]) != (3,self.N+1):
                raise ValueError(f"{key} must be (3,{self.N+1}), got {np.shape(prm[key])}")
        preference_schedule = self.preference_schedule(prm)
        Pvec = np.concatenate([
            prm["x_current"], prm["qL_lin"], prm["qR_lin"], prm["rL_ref"], prm["rR_ref"], prm["rL_env"], prm["rR_env"], prm["fL_ref"], prm["fR_ref"],
            np.asarray(prm["p_obs_horizon"], dtype=float).reshape(-1, order="F"),
            np.asarray(prm["v_obs_horizon"], dtype=float).reshape(-1, order="F"),
            prm["d_RL_ref"], prm["d_LR_ref"], np.array([prm["eta_cop"], prm["eta_f"], prm["obs_weight"]]),
            prm["tau_prev"], prm["fL_prev"], prm["fR_prev"],
            prm["ML"].reshape(-1, order="F"), prm["MR"].reshape(-1, order="F"), prm["biasL"], prm["biasR"],
            prm["pL4"], prm["JL4"].reshape(-1, order="F"), prm["pL6"], prm["JL6"].reshape(-1, order="F"), prm["pLh"], prm["JLh"].reshape(-1, order="F"),
            prm["pR4"], prm["JR4"].reshape(-1, order="F"), prm["pR6"], prm["JR6"].reshape(-1, order="F"), prm["pRh"], prm["JRh"].reshape(-1, order="F"),
            preference_schedule.reshape(-1, order="F"),
        ])
        if len(Pvec) != self.P_DIM: raise RuntimeError(f"P length {len(Pvec)} != {self.P_DIM}")
        if not np.all(np.isfinite(Pvec)):
            raise ValueError("Nonfinite MPC input")
        return Pvec

    def solve(self, prm):
        """한 번 풀고 첫 토크만 반환. 실패/비유한/제약위반 해는 적용하지 않습니다.

        50ms 예측간격과 실제 호출간격은 다를 수 있으므로 기존처럼 직전 해를
        초기 추정으로 재사용합니다. 이것은 시간 정합된 trajectory shifting은 아닙니다.
        """
        Pvec = self.pack_parameters(prm)
        x0 = (self.make_guess(prm["x_current"],prm["biasL"],prm["biasR"])
              if self.last_solution is None else self.last_solution)
        ts = time.perf_counter()
        solve_args = dict(x0=x0, lbx=self.lbx, ubx=self.ubx,
                          lbg=self.lbg, ubg=self.ubg, p=Pvec)
        # 첫 solve 이후에는 primal과 dual을 함께 재사용한다. NLP 그래프와 차원은
        # 고정되어 있으므로 매 주기 solver를 재생성하지 않는다.
        if (self.last_solution is not None and self.last_lam_x is not None
                and self.last_lam_g is not None):
            solve_args.update(lam_x0=self.last_lam_x, lam_g0=self.last_lam_g)
        sol = self.solver(**solve_args)
        elapsed = time.perf_counter()-ts
        stats = self.solver.stats()
        status = stats.get("return_status","unknown")
        sx = np.asarray(sol["x"]).reshape(-1)
        gv = np.asarray(sol["g"]).reshape(-1)
        violation = max(float(np.max(np.maximum(self.lbg-gv,0))),
                        float(np.max(np.maximum(gv-self.ubg,0))),
                        float(np.max(np.maximum(self.lbx-sx,0))),
                        float(np.max(np.maximum(sx-self.ubx,0))))
        self.last_iterations = int(stats.get("iter_count", -1))
        self.last_violation = violation
        self.last_objective = float(sol["f"])
        if (not stats.get("success",False) or not np.isfinite(sx).all()
                or not np.isfinite(gv).all() or not np.isfinite(float(sol["f"]))
                or violation>SOLUTION_FEASIBILITY_TOL):
            self.last_solution = None
            self.last_lam_x = None
            self.last_lam_g = None
            raise RuntimeError(f"Rejected solver output: {status}; violation={violation:g}")
        self.last_solution = sx.copy()
        self.last_lam_x = np.asarray(sol["lam_x"]).reshape(-1)
        self.last_lam_g = np.asarray(sol["lam_g"]).reshape(-1)
        _,_,diagnostics,costs = self.evaluate(sx,Pvec)
        self.last_diagnostics = np.asarray(diagnostics)  # (16,N+1), 최적해에 의존
        self.last_costs = np.asarray(costs).reshape(-1)
        denominator = max(abs(self.last_objective), 1.0e-12)
        self.last_cost_shares = self.last_costs / denominator
        self.last_preference = Pvec[-2*(self.N+1):].reshape(
            (2,self.N+1),order='F')[:,0].copy()
        U = sx[self.nX:].reshape((self.nu,self.N),order="F")
        return U[:,0],elapsed,status
