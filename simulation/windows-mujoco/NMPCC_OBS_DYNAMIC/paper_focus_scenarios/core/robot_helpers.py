"""첨부 코드에서 가져온 MuJoCo 조회·역기구학 보조함수. 제어 목적함수는 nmpcc.py 참조."""
import numpy as np
import mujoco
from config import *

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
    mujoco.mj_fullM(model, data, M_full)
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

