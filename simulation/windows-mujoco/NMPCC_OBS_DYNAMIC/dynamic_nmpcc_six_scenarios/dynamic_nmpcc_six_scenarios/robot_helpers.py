"""첨부 코드에서 가져온 MuJoCo 조회·역기구학 보조함수. 제어 목적함수는 nmpcc.py 참조."""
import numpy as np
import mujoco
from config import *

def smoothstep(t, t0, t1):
    """t0-t1 구간을 0-1로 매끄럽게 연결하는 cubic smoothstep."""
    if t <= t0: return 0.0
    if t >= t1: return 1.0
    s = (t - t0) / (t1 - t0)
    return s * s * (3.0 - 2.0 * s)

def get_eta_schedule(t):
    """현재 시각에서 협력지수 eta_cop과 힘지수 eta_f를 계산한다."""
    a = smoothstep(t, T_TRACK_END, T_TRACK_END + ETA_RAMP_TIME)
    ec1 = (1-a)*ETA_COP_TRACK + a*ETA_COP_COOP
    ef1 = (1-a)*ETA_F_TRACK + a*ETA_F_COOP
    b = smoothstep(t, T_COOP_END, T_COOP_END + ETA_RAMP_TIME)
    ec = (1-b)*ec1 + b*ETA_COP_FORCE
    ef = (1-b)*ef1 + b*ETA_F_FORCE
    mode = "Tracking" if t < T_TRACK_END else ("Cooperation" if t < T_COOP_END else "Force/Impedance")
    return float(ec), float(ef), mode

def get_joint_indices(model, joint_names):
    """MuJoCo joint 이름 목록을 qpos/qvel 주소 배열로 변환한다."""
    qpos_ids, qvel_ids = [], []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0: raise RuntimeError(f"Joint not found: {name}")
        qpos_ids.append(model.jnt_qposadr[jid])
        qvel_ids.append(model.jnt_dofadr[jid])
    return np.array(qpos_ids, dtype=int), np.array(qvel_ids, dtype=int)

def get_actuator_indices(model, actuator_names):
    """MuJoCo actuator 이름 목록을 actuator ID 배열로 변환한다."""
    out = []
    for name in actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0: raise RuntimeError(f"Actuator not found: {name}")
        out.append(aid)
    return np.array(out, dtype=int)

def get_body_id(model, body_name):
    """body 이름을 ID로 찾고 없으면 즉시 명확한 오류를 낸다."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0: raise RuntimeError(f"Body not found: {body_name}")
    return bid

def get_mass_matrix_arm(model, data, qvel_ids):
    """전체 MuJoCo 질량행렬에서 선택한 7축 arm 부분행렬을 추출한다."""
    # MuJoCo Python binding: mj_fullM(model, dense_destination, sparse_qM).
    # 이전 코드의 (model, data, M_full) 순서는 현재 API에서 TypeError를 낸다.
    M_full = np.zeros((model.nv, model.nv), dtype=float, order='C')
    # MuJoCo 3.11 Python: mj_fullM(model, data, destination).
    # Older wheels: mj_fullM(model, destination, data.qM).
    try:
        mujoco.mj_fullM(model, data, M_full)
    except TypeError:
        mujoco.mj_fullM(model, M_full, data.qM)
    return M_full[np.ix_(qvel_ids, qvel_ids)].copy()

def get_body_rotation(data, body_id):
    """body의 world-frame 3x3 회전행렬을 반환한다."""
    return data.xmat[body_id].reshape(3, 3).copy()

def get_body_point_position(data, body_id, local_offset):
    """body 원점이 아닌 local offset 지점의 world 위치를 계산한다."""
    return data.xpos[body_id].copy() + get_body_rotation(data, body_id) @ np.asarray(local_offset, dtype=float)

def get_body_position(data, body_id):
    """body 원점의 world 위치를 복사해 반환한다."""
    return data.xpos[body_id].copy()

def get_body_jacobian_pos(model, data, body_id, qvel_ids):
    """body 원점 병진 Jacobian에서 해당 arm의 7개 열만 추출한다."""
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
    return jacp[:, qvel_ids].copy()

def get_body_point_jacobian_pos(model, data, body_id, local_offset, qvel_ids):
    """body local offset 지점의 병진 Jacobian을 계산한다."""
    point_world = get_body_point_position(data, body_id, local_offset)
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, point_world, body_id)
    return jacp[:, qvel_ids].copy()

def solve_ee_position_ik(model, data, qpos_ids, qvel_ids, body_id, target_world, q_seed, arm_name="arm"):
    """EE tip 위치만 맞추는 damped-least-squares IK.

    시작점 배치와 목표점 도달 가능성 사전 검사에 사용한다. 자세(orientation)는
    제어하지 않으므로 final_err가 크면 더 가까운 world 좌표를 선택해야 한다.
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
    print(f"[IK:{arm_name}] target={target_world} | final={final_pos} | final_err={final_err:.5f} m")
    return q, final_pos, final_err

