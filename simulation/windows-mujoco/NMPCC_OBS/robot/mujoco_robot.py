import numpy as np
import mujoco


class MuJoCoPanda:
    def __init__(self, model, data, joint_names, site_name):
        self.model = model
        self.data = data
        self.joint_names = joint_names
        self.site_name = site_name

        self.joint_ids = []
        self.qpos_ids = []
        self.qvel_ids = []

        for name in joint_names:
            jid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name
            )

            if jid == -1:
                raise ValueError(f"조인트 이름을 찾을 수 없습니다: {name}")

            self.joint_ids.append(jid)
            self.qpos_ids.append(model.jnt_qposadr[jid])
            self.qvel_ids.append(model.jnt_dofadr[jid])

        self.site_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            site_name
        )

        if self.site_id == -1:
            raise ValueError(f"사이트 이름을 찾을 수 없습니다: {site_name}")

        self.nq = len(joint_names)

    def get_q(self):
        return self.data.qpos[self.qpos_ids].copy()

    def get_qdot(self):
        return self.data.qvel[self.qvel_ids].copy()

    def get_ee_position(self):
        return self.data.site_xpos[self.site_id].copy()

    def get_ee_rotation(self):
        return self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def get_jacobian_pos(self):
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        mujoco.mj_jacSite(
            self.model,
            self.data,
            jacp,
            jacr,
            self.site_id
        )

        return jacp[:, self.qvel_ids].copy()

    def get_ee_velocity(self):
        J = self.get_jacobian_pos()
        qdot = self.get_qdot()
        return J @ qdot

    def get_mass_matrix(self):
        M_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M_full, self.data.qM)

        return M_full[np.ix_(self.qvel_ids, self.qvel_ids)].copy()

    def get_bias_force(self):
        return self.data.qfrc_bias[self.qvel_ids].copy()

    def set_ctrl_first7(self, ctrl):
        ctrl = np.asarray(ctrl)

        if ctrl.shape[0] != 7:
            raise ValueError(f"ctrl 크기가 맞지 않습니다. 현재: {ctrl.shape}, 필요: 7")

        self.data.ctrl[:7] = ctrl