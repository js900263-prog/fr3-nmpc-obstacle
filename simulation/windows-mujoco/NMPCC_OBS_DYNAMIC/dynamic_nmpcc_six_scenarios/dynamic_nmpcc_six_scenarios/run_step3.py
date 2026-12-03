"""실행 입구. config.py -> 상태 조회 -> solver -> 첫 토크 적용 -> 로그/그래프.

예: python run_step3.py --xml "../NMPCC_OBS/assets/dual_panda_same_direction_torque.xml"
이 코드는 기존 프로젝트의 XML/mesh 자산을 사용합니다. 새 자산을 만들지 않습니다.
"""
import argparse
import contextlib
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import config as active_config
from config import *
from distance_only import arm_diagnostics_np
from nmpcc import DualMirrorCoopForceObsNMPCC, mult_error_np
from benchmark_metrics import compute_run_metrics
from benchmark_scenarios import (BenchmarkObstacle, METHODS, SCENARIOS,
                                 get_method, get_scenario)
from prediction_models import PREDICTOR_NAMES, predictor_for_method

def parse_args():
    """단일 실험의 시나리오, 제어방법, 예측설정과 출력경로를 해석한다."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xml', help='기존 dual_panda_same_direction_torque.xml 절대/상대 경로')
    parser.add_argument('--check-model',action='store_true',help='기존 XML/mesh/이름만 점검하고 종료')
    parser.add_argument('--headless',action='store_true',help='MuJoCo viewer 없이 실행')
    parser.add_argument('--static-distance',action='store_true',help='동일한 정적 기준거리로 비교')
    parser.add_argument('--scenario',choices=sorted(SCENARIOS),default=DEFAULT_SCENARIO)
    parser.add_argument('--method',choices=sorted(METHODS),default=DEFAULT_METHOD)
    parser.add_argument('--predictor', choices=('auto',) + PREDICTOR_NAMES, default='auto',
                        help='auto는 M1=current hold, M2~M5=CV; 나머지는 predictor ablation')
    parser.add_argument('--allow-oracle-diagnostic', action='store_true',
                        help='oracle predictor의 성능상한 진단 실행을 명시적으로 허용')
    parser.add_argument('--pass-behind', choices=('config','on','off'), default='config',
                        help='방향 편향 ablation. config는 config.py 값을 사용')
    parser.add_argument('--geometry',choices=('center','surface'),default=DEFAULT_GEOMETRY,
                        help='surface는 장애물/대표점 반경을 빼고 표면 여유거리로 평가')
    parser.add_argument('--seed',type=int,default=None,
                        help='랜덤 가속도 시나리오 재현 시드')
    parser.add_argument('--horizon',type=int,default=MPC_N,
                        help='MPC 입력 단계 수 N')
    parser.add_argument('--mpc-dt',type=float,default=MPC_DT,
                        help='MPC 예측 단계 간격 [s]')
    parser.add_argument('--list-benchmarks',action='store_true',help='시나리오와 비교방법 목록 출력 후 종료')
    parser.add_argument('--seconds',type=float,default=None,
                        help='생략하면 각 시나리오 권장 실행시간 사용')
    parser.add_argument('--output',default=None)
    parser.add_argument('--no-plots',action='store_true',help='NPZ/JSON만 저장')
    args=parser.parse_args()
    if args.list_benchmarks:
        print('\n[Scenarios]')
        for item in SCENARIOS.values():
            print(f'  {item.name}: {item.description} | r={item.radius_m:.3f} m | T={item.recommended_duration_s:.1f} s')
        print('\n[Methods]')
        for item in METHODS.values(): print(f'  {item.name}: {item.description}')
        return args
    from project_paths import resolve_xml
    try:
        args.xml = str(resolve_xml(args.xml))
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.seconds is not None and args.seconds<=0: parser.error('--seconds must be positive')
    if args.horizon < 1: parser.error('--horizon must be at least 1')
    if args.mpc_dt <= 0: parser.error('--mpc-dt must be positive')
    if args.predictor == 'oracle' and not args.allow_oracle_diagnostic:
        parser.error('oracle is diagnostic only; add --allow-oracle-diagnostic')
    return args


def main():
    """모델 초기화부터 receding-horizon 제어, 로그 저장까지 전체 실험을 수행한다."""
    args=parse_args()
    if args.list_benchmarks:
        return
    print('[CONFIG FILE]', Path(active_config.__file__).resolve(), flush=True)
    # 1) 실험 정의 확정: 실제 장애물 운동과 MPC가 보는 예측정책을 분리한다.
    scenario = get_scenario(args.scenario)
    if args.seed is not None:
        scenario = replace(scenario, seed=args.seed)
    method = get_method(args.method)
    predictor = predictor_for_method(
        method.prediction_policy, args.predictor,
        acceleration_lpf_alpha=PREDICTOR_ACCEL_LPF_ALPHA,
        max_acceleration_mps2=PREDICTOR_MAX_ACCEL_MPS2,
        max_predicted_speed_mps=PREDICTOR_MAX_SPEED_MPS)
    if args.seconds is None:
        args.seconds = scenario.recommended_duration_s
    # 제어 수학의 단위 검증에는 MuJoCo가 필요하지 않습니다. 실행할 때만 import.
    # 2) 물리 모델 로딩: 수학 단위시험은 MuJoCo 없이 실행 가능하도록 지연 import한다.
    import mujoco
    import mujoco.viewer
    from robot_helpers import (get_joint_indices,get_actuator_indices,get_body_id,
        solve_ee_position_ik,get_body_point_position,get_body_position,
        get_body_jacobian_pos,get_body_point_jacobian_pos,get_mass_matrix_arm,get_eta_schedule)
    print('[Existing XML]', Path(args.xml).resolve(),flush=True)
    model = mujoco.MjModel.from_xml_path(args.xml); data = mujoco.MjData(model)
    qposL, qvelL = get_joint_indices(model, [f"left_joint{i}" for i in range(1,8)])
    qposR, qvelR = get_joint_indices(model, [f"right_joint{i}" for i in range(1,8)])
    actL = get_actuator_indices(model, [f"left_actuator{i}" for i in range(1,8)])
    actR = get_actuator_indices(model, [f"right_actuator{i}" for i in range(1,8)])
    ids = {"L4": get_body_id(model,"left_link4"), "L6": get_body_id(model,"left_link6"), "Lh": get_body_id(model,"left_hand"),
           "R4": get_body_id(model,"right_link4"), "R6": get_body_id(model,"right_link6"), "Rh": get_body_id(model,"right_hand")}
    if args.check_model:
        print('[MODEL CHECK PASS] XML/mesh load; 14 arm joints; 14 torque actuators; 6 tracked bodies.')
        print(f'[Timing] physics dt={model.opt.timestep}; solve period={SOLVE_EVERY*model.opt.timestep}; prediction dt={args.mpc_dt}; N={args.horizon}')
        return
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
    print('[Effective targets]',
          'mode=', TASK_POINT_MODE,
          '| left=', rL_ref,
          '| right=', rR_ref,
          flush=True)

    # 설정 숫자가 적용되는 것과 실제 로봇이 그 좌표에 닿는 것은 별개다.
    # 임시 IK 검사 후 qpos/qvel 전체를 복원하므로 실제 시작 상태는 변하지 않는다.
    if CHECK_TARGET_REACHABILITY:
        saved_qpos = data.qpos.copy()
        saved_qvel = data.qvel.copy()
        _, reached_left, target_error_left = solve_ee_position_ik(
            model, data, qposL, qvelL, ids['Lh'], rL_ref,
            data.qpos[qposL].copy(), 'left target check')
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        mujoco.mj_forward(model, data)

        _, reached_right, target_error_right = solve_ee_position_ik(
            model, data, qposR, qvelR, ids['Rh'], rR_ref,
            data.qpos[qposR].copy(), 'right target check')
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        mujoco.mj_forward(model, data)

        print('[Target IK check]',
              f'left_error={target_error_left:.5f} m reached={reached_left}',
              f'| right_error={target_error_right:.5f} m reached={reached_right}',
              flush=True)
        worst_target_error = max(target_error_left, target_error_right)
        if worst_target_error > TARGET_IK_WARN_TOL:
            message = (
                '설정한 목표점이 현재 Panda 설치/관절한계에서 도달하기 어렵습니다. '
                f'최대 IK 오차={worst_target_error:.4f} m, '
                f'허용={TARGET_IK_WARN_TOL:.4f} m. '
                'LEFT_REF_WORLD/RIGHT_REF_WORLD를 작업공간 안으로 조정하세요.')
            if STOP_ON_UNREACHABLE_TARGET:
                raise RuntimeError(message)
            print('[WARN: UNREACHABLE TARGET]', message, flush=True)
    rL_env = rL_ref + LEFT_ENV_OFFSET_FROM_REF; rR_env = rR_ref + RIGHT_ENV_OFFSET_FROM_REF
    p_obs_static = 0.5*(rL_ref + rR_ref) + OBSTACLE_LATERAL_OFFSET if OBSTACLE_MODE == "between_targets" else OBSTACLE_WORLD.copy()

    # 각 팔의 장애물 없는 직선 경로 중간점을 차례로 가로지르는 왕복 궤적입니다.
    cross_left = rL_init + DYNAMIC_CROSS_FRACTION * (rL_ref - rL_init)
    cross_right = rR_init + DYNAMIC_CROSS_FRACTION * (rR_ref - rR_init)
    sweep_vector = cross_right - cross_left
    sweep_distance = float(np.linalg.norm(sweep_vector))
    if sweep_distance < 1.0e-6:
        raise RuntimeError("Left/right crossing points are too close to define an obstacle sweep.")
    sweep_axis = sweep_vector / sweep_distance
    sweep_center = 0.5 * (cross_left + cross_right)
    sweep_amplitude = sweep_axis * (0.5 * sweep_distance + DYNAMIC_SWEEP_EXTRA)

    obstacle_motion = BenchmarkObstacle(
        scenario, cross_left, cross_right, extra_m=DYNAMIC_SWEEP_EXTRA,
        simulation_duration_s=args.seconds,
        prediction_padding_s=args.horizon * args.mpc_dt + 0.5)
    initial_obstacle_prediction = obstacle_motion.true_prediction(0.0, args.mpc_dt, args.horizon)
    p_obs_now = initial_obstacle_prediction.positions[0].copy()
    p_obs_initial = p_obs_now.copy()
    d_RL_ref = rR_ref - rL_ref; d_LR_ref = rL_ref - rR_ref
    print("\n[Initial]")
    print("rL_init:", rL_init); print("rR_init:", rR_init)
    print("rL_ref :", rL_ref); print("rR_ref :", rR_ref)
    print("d_RL_ref:", d_RL_ref); print("obstacle initial:", p_obs_initial, "D_SAFE:", D_SAFE, "D_INFLUENCE:", D_INFLUENCE)
    print("[Benchmark] scenario=", scenario.name, "|", scenario.description)
    print("[Dynamic obstacle] motion=", scenario.motion,
          "| cross_left=", cross_left, "| cross_right=", cross_right,
          "| episode=", obstacle_motion.episode_metadata())
    print("This is actual dual XML. Right arm is not virtual; both bases face the SAME direction (parallel mounting).")
    print("[Method]", "DISTANCE_ONLY", "rho_obs=", RHO_OBS, "rho_obj=", RHO_OBJ)
    print("[Object/force stability costs]",
          "relative=", USE_RELATIVE_OBJECT_STABILITY_COST,
          "tau_delta=", USE_FORCE_SMOOTH_TORQUE_DELTA_COST,
          "force_stable=", USE_FORCE_STABILITY_COST)
    dynamic=method.dynamic_preference and not args.static_distance
    surface_geometry=(args.geometry=='surface')
    # 3) 시나리오/비교방법에서 확정한 옵션으로 CasADi NLP를 한 번 생성한다.
    pass_behind_enabled = (USE_PASS_BEHIND_COST if args.pass_behind == 'config'
                           else args.pass_behind == 'on')
    controller=DualMirrorCoopForceObsNMPCC(
        N=args.horizon,
        dt=args.mpc_dt,
        dynamic=dynamic,
        surface_geometry=surface_geometry,
        obstacle_radius=obstacle_motion.radius_m,
        robot_point_radii=ROBOT_POINT_RADII_M,
        risk_weights=method.risk_weights_m,
        preference_mode=method.preference_mode,
        uncertainty_growth_mps=method.uncertainty_growth_mps,
        pass_behind_enabled=pass_behind_enabled,
        pass_behind_weight=PASS_BEHIND_WEIGHT,
        pass_behind_margin=PASS_BEHIND_MARGIN,
    )
    mode_name=f'{scenario.name}__{method.name}__{args.geometry}'
    from project_paths import default_result_directory
    output=Path(args.output) if args.output else default_result_directory(mode_name)
    output.mkdir(parents=True,exist_ok=True)
    logs={key:[] for key in ['time','rL','rR','distance','diagnostics','p_obs','v_obs',
                            'tau','qdot','d_pref_control','target_error','relative_error',
                            'relative_velocity','force_error','prediction_rmse','prediction_max',
                            'estimated_obstacle_acceleration','risk_contributions','d_pref_raw',
                            'd_pref_min_saturated','d_pref_max_saturated','pass_signed_coordinate',
                            'solve_event','step_solve_duration','status','fallback']}
    solves={key:[] for key in ['time','horizon','costs','solve_time','status','success',
                              'prediction_rmse','prediction_max','predicted_positions',
                              'predicted_velocities','true_positions','true_velocities',
                              'position_error_by_stage','velocity_error_by_stage',
                              'estimated_acceleration','iterations','constraint_violation',
                              'objective','cost_shares']}
    tau_cmd=np.clip(np.r_[data.qfrc_bias[qvelL],data.qfrc_bias[qvelR]],-TAU_LIMIT,TAU_LIMIT)
    step_count=0
    failure_streak=0
    termination='completed'
    last_status='initializing'
    solve_period=SOLVE_EVERY*float(model.opt.timestep)
    print('[Benchmark controller] preference mode=', method.preference_mode,
          '| uncertainty growth=', method.uncertainty_growth_mps, 'm/s')
    print('[Predictor]', predictor.settings())
    print('[Directional avoidance] pass-behind=', controller.pass_behind_enabled,
          '| weight=', controller.pass_behind_weight,
          '| margin=', controller.pass_behind_margin, 'm')
    print(f'[Method] {method.name}: {method.description}')
    print(f'[STEP3] mode={mode_name}; P_DIM={controller.P_DIM}; w_fixed={W_PREF_FIXED}')
    print(f'[Timing] solve period={solve_period:.6f}s; prediction dt={controller.dt:.6f}s; N={controller.N}')
    print('[Distances]', 'surface clearance' if surface_geometry else 'center distance',
          '| robot point radii=', controller.robot_point_radii,
          '| obstacle radius=', controller.obstacle_radius)
    print('[Obstacle] visualization + analytical avoidance model; no physical obstacle geom added.')

    def draw(viewer,diag):
        """실제 장애물 중심은 하나입니다. 두 선호구는 팔별 비용 경계입니다."""
        viewer.user_scn.ngeom=0
        draw_offset=(obstacle_motion.radius_m+max(ROBOT_POINT_RADII_M)) if surface_geometry else 0.0
        visual_half_size=getattr(obstacle_motion,'visual_half_size_m',None)
        if visual_half_size is not None:
            g=viewer.user_scn.geoms[viewer.user_scn.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_BOX,np.asarray(visual_half_size),p_obs_now,
                               np.eye(3).reshape(-1),[.6,0,.6,.55])
            viewer.user_scn.ngeom+=1
        else:
            g=viewer.user_scn.geoms[viewer.user_scn.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,
                               [max(obstacle_motion.radius_m,0.005),0,0],p_obs_now,
                               np.eye(3).reshape(-1),[.6,0,.6,.30])
            viewer.user_scn.ngeom+=1
        markers=[(p_obs_now,[1,0,0,0.20],draw_offset+D_SAFE),
                 (p_obs_now,[1,.6,0,.04],draw_offset+D_INFLUENCE),
                 (p_obs_now,[0,.3,1,.07],draw_offset+float(diag[0,6])),
                 (p_obs_now,[0,.8,.1,.07],draw_offset+float(diag[1,6])),
                 (rL_ref,[0,.3,1,1],.015),(rR_ref,[0,.8,.1,1],.015)]
        for pos,color,radius in markers:
            g=viewer.user_scn.geoms[viewer.user_scn.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,[radius,0,0],pos,
                               np.eye(3).reshape(-1),color)
            viewer.user_scn.ngeom+=1

    # 4) receding-horizon loop: 측정 -> 예측 -> solve -> 첫 토크 적용을 반복한다.
    viewer_context=(mujoco.viewer.launch_passive(model,data)
                    if not args.headless else contextlib.nullcontext(None))
    try:
        with viewer_context as viewer:
            while data.time < args.seconds:
                if viewer is not None and not viewer.is_running():
                    termination='viewer_closed'; break
                # [A] 모두 같은 시각 t의 상태. mj_step 전 로그를 남겨 시간 불일치 방지.
                mujoco.mj_forward(model,data)
                t=float(data.time)
                eta_cop,eta_f,_=get_eta_schedule(t)
                qL,qR=data.qpos[qposL].copy(),data.qpos[qposR].copy()
                qLd,qRd=data.qvel[qvelL].copy(),data.qvel[qvelR].copy()
                points=[]; jacobians=[]
                for arm,qvel_ids in [('L',qvelL),('R',qvelR)]:
                    ps=[get_body_position(data,ids[arm+'4']),get_body_position(data,ids[arm+'6']),
                        get_body_point_position(data,ids[arm+'h'],EE_LOCAL_OFFSET_IN_HAND)]
                    js=[get_body_jacobian_pos(model,data,ids[arm+'4'],qvel_ids),
                        get_body_jacobian_pos(model,data,ids[arm+'6'],qvel_ids),
                        get_body_point_jacobian_pos(model,data,ids[arm+'h'],EE_LOCAL_OFFSET_IN_HAND,qvel_ids)]
                    points.append(ps); jacobians.append(js)
                velocities=[[j@qd for j in js] for js,qd in zip(jacobians,[qLd,qRd])]
                true_prediction=obstacle_motion.true_prediction(t,controller.dt,controller.N)
                p_obs_now=true_prediction.positions[0].copy()
                v_obs_now=true_prediction.velocities[0].copy()
                prediction=predictor.predict(
                    p_obs_now, v_obs_now, t, controller.dt, controller.N,
                    oracle_times=(true_prediction.times if predictor.name == 'oracle' else None),
                    oracle_positions=(true_prediction.positions if predictor.name == 'oracle' else None),
                    oracle_velocities=(true_prediction.velocities if predictor.name == 'oracle' else None))
                prediction_error=np.linalg.norm(
                    prediction.positions-true_prediction.positions,axis=1)
                prediction_velocity_error=np.linalg.norm(
                    prediction.velocities-true_prediction.velocities,axis=1)
                current_diag=np.array([arm_diagnostics_np(
                        ps,vs,p_obs_now,v_obs_now,eta_f,dynamic,
                        controller.combined_radii,controller.risk_weights)
                                       for ps,vs in zip(points,velocities)])
                fL=K_ENV@(rL_env-points[0][2]) if USE_ENV_FORCE_IN_PLANT else np.zeros(3)
                fR=K_ENV@(rR_env-points[1][2]) if USE_ENV_FORCE_IN_PLANT else np.zeros(3)
                biasL,biasR=data.qfrc_bias[qvelL].copy(),data.qfrc_bias[qvelR].copy()
                elapsed=np.nan
                event=(step_count % SOLVE_EVERY==0)
                used_fallback=False
                if event:
                    # [B] 외부 입력: 상태/모델/목표/장애물 위치열+속도열.
                    # current_preference()가 solve 전에 현재 위험도로 Dpref를 계산해 P에 추가합니다.
                    prm=dict(x_current=np.r_[qL,qLd,qR,qRd],qL_lin=qL,qR_lin=qR,
                        rL_ref=rL_ref,rR_ref=rR_ref,rL_env=rL_env,rR_env=rR_env,
                        fL_ref=F_REF_LEFT,fR_ref=F_REF_RIGHT,
                        p_obs_horizon=prediction.positions.T.copy(),
                        v_obs_horizon=prediction.velocities.T.copy(),
                        d_RL_ref=d_RL_ref,d_LR_ref=d_LR_ref,eta_cop=eta_cop,eta_f=eta_f,
                        obs_weight=OBS_WEIGHT,tau_prev=tau_cmd.copy(),fL_prev=fL,fR_prev=fR,
                        ML=get_mass_matrix_arm(model,data,qvelL),MR=get_mass_matrix_arm(model,data,qvelR),
                        biasL=biasL,biasR=biasR)
                    for arm,ps,js in zip(['L','R'],points,jacobians):
                        for point,position,jac in zip(['4','6','h'],ps,js):
                            prm['p'+arm+point]=position; prm['J'+arm+point]=jac
                    started=time.perf_counter()
                    try:
                        tau_cmd,_,last_status=controller.solve(prm)
                        failure_streak=0
                        success=True
                    except Exception as exc:
                        failure_streak+=1; success=False
                        controller.last_solution=None
                        controller.last_lam_x=None; controller.last_lam_g=None
                        last_status=str(exc)
                        print(f'[SOLVER REJECTED] {last_status}',flush=True)
                    elapsed=time.perf_counter()-started
                    # 솔버가 성공한 시각만 유효한 horizon을 저장합니다. 이전 성공값 재사용 금지.
                    solves['time'].append(t); solves['solve_time'].append(elapsed)
                    solves['status'].append(last_status); solves['success'].append(success)
                    solves['horizon'].append(controller.last_diagnostics.copy() if success
                                             else np.full((16,controller.N+1),np.nan))
                    solves['costs'].append(controller.last_costs.copy() if success
                                           else np.full(len(controller.cost_names),np.nan))
                    solves['prediction_rmse'].append(float(np.sqrt(np.mean(prediction_error**2))))
                    solves['prediction_max'].append(float(np.max(prediction_error)))
                    solves['predicted_positions'].append(prediction.positions.copy())
                    solves['predicted_velocities'].append(prediction.velocities.copy())
                    solves['true_positions'].append(true_prediction.positions.copy())
                    solves['true_velocities'].append(true_prediction.velocities.copy())
                    solves['position_error_by_stage'].append(prediction_error.copy())
                    solves['velocity_error_by_stage'].append(prediction_velocity_error.copy())
                    solves['estimated_acceleration'].append(prediction.estimated_acceleration.copy())
                    solves['iterations'].append(controller.last_iterations if success else np.nan)
                    solves['constraint_violation'].append(controller.last_violation if success else np.nan)
                    solves['objective'].append(controller.last_objective if success else np.nan)
                    solves['cost_shares'].append(controller.last_cost_shares.copy() if success
                                                 else np.full(len(controller.cost_names),np.nan))
                if failure_streak:
                    # [C] 실패했을 때 무한히 직전 토크를 유지하지 않습니다.
                    # 외부에 가한 가상 환경힘을 상쇄하고 qdot을 감쇠합니다.
                    # 충돌 회피/안전정지를 보장하지 않는 시뮬레이션용 제한적 fallback.
                    tau_cmd=np.r_[biasL-jacobians[0][2].T@fL-FALLBACK_DAMPING*qLd,
                                  biasR-jacobians[1][2].T@fR-FALLBACK_DAMPING*qRd]
                    used_fallback=True
                tau_cmd=np.clip(tau_cmd,-TAU_LIMIT,TAU_LIMIT)
                if not np.isfinite(tau_cmd).all():
                    termination='nonfinite_command'; break
                # [D] 현재 상태와 다음 구간에 적용할 명령을 구분해서 저장합니다.
                risk_contributions = current_diag[:, 3:6] * np.asarray(controller.risk_weights)[None, :]
                d_pref_raw = current_diag[:, 7] + np.sum(risk_contributions, axis=1)
                speed_norm = float(np.linalg.norm(v_obs_now))
                if speed_norm > 1.0e-8:
                    direction = v_obs_now / speed_norm
                    pass_signed = np.array([np.dot(direction, ps[2] - p_obs_now) for ps in points])
                else:
                    pass_signed = np.full(2, np.nan)
                values=dict(time=t,rL=points[0][2],rR=points[1][2],
                    distance=(np.linalg.norm(np.asarray(points)-p_obs_now,axis=2)
                              - np.asarray(controller.combined_radii)[None,:]),
                    diagnostics=current_diag,p_obs=p_obs_now,v_obs=v_obs_now,tau=tau_cmd.copy(),
                    qdot=np.r_[qLd,qRd],
                    d_pref_control=(controller.last_preference.copy() if controller.last_preference is not None and not used_fallback else np.full(2,np.nan)),
                    target_error=[np.linalg.norm(points[0][2]-rL_ref),np.linalg.norm(points[1][2]-rR_ref)],
                    relative_error=(points[1][2]-points[0][2])-d_RL_ref,
                    relative_velocity=velocities[1][2]-velocities[0][2],
                    force_error=np.stack([fL-F_REF_LEFT,fR-F_REF_RIGHT]),
                    prediction_rmse=float(np.sqrt(np.mean(prediction_error**2))),
                    prediction_max=float(np.max(prediction_error)),
                    estimated_obstacle_acceleration=prediction.estimated_acceleration,
                    risk_contributions=risk_contributions,d_pref_raw=d_pref_raw,
                    d_pref_min_saturated=d_pref_raw <= current_diag[:,7] + 1.0e-9,
                    d_pref_max_saturated=d_pref_raw >= D_PREF_MAX - 1.0e-9,
                    pass_signed_coordinate=pass_signed,
                    solve_event=event,step_solve_duration=elapsed,status=last_status,fallback=used_fallback)
                for key,value in values.items(): logs[key].append(value)
                if failure_streak>=MAX_CONSECUTIVE_FAILURES:
                    termination='consecutive_solver_failures'; break
                # [E] 물리 시뮬레이터에 첫 토크만 적용. 미래 U[:,1:]는 실행하지 않음.
                data.qfrc_applied[:]=0
                if USE_ENV_FORCE_IN_PLANT:
                    data.qfrc_applied[qvelL]=jacobians[0][2].T@fL
                    data.qfrc_applied[qvelR]=jacobians[1][2].T@fR
                data.ctrl[actL]=tau_cmd[:7]; data.ctrl[actR]=tau_cmd[7:]
                for name in ['left_actuator8','right_actuator8']:
                    aid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,name)
                    if aid>=0: data.ctrl[aid]=GRIPPER_CTRL
                if viewer is not None:
                    with viewer.lock(): draw(viewer,current_diag)
                    viewer.sync()
                mujoco.mj_step(model,data)
                step_count+=1
                if step_count%50==0:
                    print(f't={t:.3f} | Dpref L/R={current_diag[:,6]} | {last_status}',flush=True)
    except KeyboardInterrupt:
        termination='interrupted'
    except Exception:
        termination='runtime_exception'
        raise
    finally:
        # 예외/창 닫힘/연속 실패 모두 로그를 저장합니다. 완료 상태를 섞지 않습니다.
        arrays={key:np.asarray(value) for key,value in logs.items()}
        arrays.update({'solve_'+key:np.asarray(value) for key,value in solves.items()})
        np.savez_compressed(output/'run_logs.npz',**arrays,cost_names=np.asarray(controller.cost_names),
                            d_safe=D_SAFE,d_inf=D_INFLUENCE,d_pref_max=D_PREF_MAX,w_pref=W_PREF_FIXED,
                            dynamic=dynamic,termination=termination,rL_init=rL_init,rR_init=rR_init,
                            rL_ref=rL_ref,rR_ref=rR_ref,
                            scenario=scenario.name,method=method.name,geometry=args.geometry,
                            obstacle_radius=obstacle_motion.radius_m,
                            obstacle_initial_speed=obstacle_motion.initial_speed_mps,
                            obstacle_lateral_offset=obstacle_motion.lateral_offset_m,
                            robot_point_radii=np.asarray(controller.robot_point_radii),
                            risk_weights=np.asarray(controller.risk_weights),
                            preference_mode=method.preference_mode,
                            uncertainty_growth_mps=method.uncertainty_growth_mps,
                            mpc_horizon=controller.N,mpc_dt=controller.dt,
                            predictor_name=predictor.name,
                            predictor_settings_json=json.dumps(predictor.settings()),
                            distance_profile=DISTANCE_PROFILE_NAME)
        success=np.asarray(solves['success'],dtype=bool)
        timings=np.asarray(solves['solve_time'])
        summary=dict(mode=mode_name,scenario=scenario.name,method=method.name,
            scenario_description=scenario.description,geometry=args.geometry,
            obstacle_radius_m=obstacle_motion.radius_m,
            obstacle_initial_speed_mps=obstacle_motion.initial_speed_mps,
            obstacle_lateral_offset_m=obstacle_motion.lateral_offset_m,
            random_seed=scenario.seed,
            risk_weights_m=method.risk_weights_m,
            termination=termination,logged_samples=len(logs['time']),
            solve_count=len(success),solver_success_count=int(success.sum()),
            solver_failure_count=int((~success).sum()),
            deadline_misses=int(np.sum(timings>solve_period)),solve_period_s=solve_period,
            deadline_miss_ratio=(float(np.mean(timings>solve_period)) if len(timings) else None),
            solver_success_rate=(float(np.mean(success)) if len(success) else None),
            mpc_prediction_dt_s=controller.dt,mpc_horizon=controller.N,
            prediction_horizon_s=controller.N*controller.dt,parameter_count=controller.P_DIM,
            static_pref_cap_m=STATIC_PREF_CAP,dynamic_pref_cap_m=D_PREF_MAX,
            distance_profile=DISTANCE_PROFILE_NAME,d_safe_m=D_SAFE,
            d_influence_m=D_INFLUENCE,d_pref_min_m=D_PREF_MIN,
            obstacle_weight=OBS_WEIGHT,
            w_pref_fixed=W_PREF_FIXED,physical_collision_obstacle=False,
            prediction_policy=method.prediction_policy,predictor=predictor.settings(),
            predictor_override=args.predictor,oracle_upper_bound=(predictor.name == 'oracle'),
            preference_mode=method.preference_mode,dynamic_preference=dynamic,
            uncertainty_growth_mps=method.uncertainty_growth_mps)
        summary.update(pass_behind_enabled=controller.pass_behind_enabled,
                       pass_behind_weight=controller.pass_behind_weight,
                       pass_behind_margin_m=controller.pass_behind_margin)
        if logs['time']:
            metric_arrays = dict(arrays, rL_init=rL_init, rR_init=rR_init,
                                 rL_ref=rL_ref, rR_ref=rR_ref)
            summary.update(compute_run_metrics(metric_arrays,D_SAFE,TTC_CRITICAL))
            summary['distance_definition']='surface_clearance' if surface_geometry else 'center_distance'
        if len(timings):
            summary.update(solve_time_p50_s=float(np.quantile(timings,.5)),
                           solve_time_p95_s=float(np.quantile(timings,.95)),solve_time_max_s=float(timings.max()))
        (output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(summary,indent=2,ensure_ascii=False))
        if not args.no_plots and len(logs['time']):
            from plots import plot_run
            plot_run(output/'run_logs.npz',output)
        print(f'[Saved] {output.resolve()}')

if __name__=='__main__': main()
