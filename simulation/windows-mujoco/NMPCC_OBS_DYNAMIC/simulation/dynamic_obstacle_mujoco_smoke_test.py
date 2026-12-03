from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np

from controller.dynamic_obstacle import DynamicObstacleModel


MJCF = """
<mujoco model="dynamic_obstacle_smoke_test">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <visual>
        <headlight ambient="0.45 0.45 0.45"
                   diffuse="0.8 0.8 0.8"
                   specular="0.2 0.2 0.2"/>
        <rgba haze="0.15 0.25 0.35 1"/>
        <global azimuth="135" elevation="-20"/>
    </visual>

    <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>

        <geom name="ground"
              type="plane"
              size="2 2 0.1"
              rgba="0.82 0.84 0.88 1"/>

        <body name="dynamic_obstacle"
              mocap="true"
              pos="0.45 0 0.45">

            <geom name="dynamic_obstacle_geom"
                  type="sphere"
                  size="0.065"
                  rgba="0.92 0.12 0.12 1"/>
        </body>

        <body name="reference_marker"
              pos="0.45 0 0.45">
            <geom type="sphere"
                  size="0.012"
                  rgba="0.1 0.2 0.9 0.8"
                  contype="0"
                  conaffinity="0"/>
        </body>
    </worldbody>
</mujoco>
"""


def main() -> None:
    model = mujoco.MjModel.from_xml_string(MJCF)
    data = mujoco.MjData(model)

    obstacle_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "dynamic_obstacle",
    )

    if obstacle_body_id < 0:
        raise RuntimeError("dynamic_obstacle body를 찾지 못했습니다.")

    mocap_id = int(model.body_mocapid[obstacle_body_id])

    if mocap_id < 0:
        raise RuntimeError("dynamic_obstacle body가 mocap body가 아닙니다.")

    obstacle = DynamicObstacleModel(
        position0=np.array([0.45, 0.00, 0.45]),
        amplitude=np.array([0.00, 0.20, 0.00]),
        omega=1.20,
        phase=0.0,
        mode="sinusoidal",
    )

    duration_s = 10.0
    viewer_rate_hz = 60.0
    frame_period = 1.0 / viewer_rate_hz

    print("==========================================")
    print("MuJoCo dynamic obstacle smoke test")
    print("Motion: sinusoidal movement along Y axis")
    print("Duration: 10 seconds")
    print("Viewer를 닫으면 조기 종료됩니다.")
    print("==========================================")

    start_time = time.perf_counter()
    last_print_second = -1

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            loop_start = time.perf_counter()
            elapsed = loop_start - start_time

            if elapsed >= duration_s:
                break

            state = obstacle.state_at(elapsed)

            data.mocap_pos[mocap_id, :] = state.position
            data.mocap_quat[mocap_id, :] = np.array(
                [1.0, 0.0, 0.0, 0.0],
                dtype=float,
            )

            mujoco.mj_forward(model, data)
            viewer.sync()

            current_second = int(elapsed)

            if current_second != last_print_second:
                last_print_second = current_second

                print(
                    f"t={elapsed:5.2f} s | "
                    f"p_obs={np.round(state.position, 4)} | "
                    f"v_obs={np.round(state.velocity, 4)}"
                )

            elapsed_loop = time.perf_counter() - loop_start
            remaining = frame_period - elapsed_loop

            if remaining > 0.0:
                time.sleep(remaining)

    print("[PASS] Dynamic obstacle MuJoCo smoke test completed.")


if __name__ == "__main__":
    main()
