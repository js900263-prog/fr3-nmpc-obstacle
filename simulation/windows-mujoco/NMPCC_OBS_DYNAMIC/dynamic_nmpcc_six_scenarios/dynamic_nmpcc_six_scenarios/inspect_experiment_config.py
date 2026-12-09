"""MuJoCo를 열지 않고 현재 적용될 실험 설정을 확인하는 도구.

실행::

    python inspect_experiment_config.py

출력되는 ``CONFIG FILE`` 경로가 자신이 수정한 파일과 다르면 다른 복사본을
실행하고 있는 것이다. 이 도구는 좌표의 기하학적 값은 보여주지만 실제 Panda
도달 가능성은 MuJoCo 모델이 필요한 ``run_step3.py``의 Target IK check가 판정한다.
"""
from pathlib import Path

import config
from benchmark_scenarios import METHODS, SCENARIOS


def main() -> None:
    """사용자가 자주 조정하는 설정과 모든 시나리오/방법을 출력한다."""
    print('=' * 78)
    print('[CONFIG FILE]', Path(config.__file__).resolve())
    print('[Target mode]', config.TASK_POINT_MODE)
    print('[Left target]', config.LEFT_REF_WORLD)
    print('[Right target]', config.RIGHT_REF_WORLD)
    print('[Start mode]', config.START_POINT_MODE)
    print('[Left start]', config.LEFT_START_WORLD)
    print('[Right start]', config.RIGHT_START_WORLD)
    print('[Default run]', config.DEFAULT_SCENARIO, config.DEFAULT_METHOD,
          config.DEFAULT_GEOMETRY)
    print('[MPC]', f'N={config.MPC_N}', f'dt={config.MPC_DT}',
          f'lookahead={config.MPC_N * config.MPC_DT:.3f} s')
    print('[Distance]', f'D_SAFE={config.D_SAFE}',
          f'D_PREF=[{config.D_PREF_MIN}, {config.D_PREF_MAX}]',
          f'D_INFLUENCE={config.D_INFLUENCE}')
    print('[Obstacle cost]', f'enabled={config.USE_OBSTACLE_COST}',
          f'OBS_WEIGHT={config.OBS_WEIGHT}',
          f'W_PREF_FIXED={config.W_PREF_FIXED}')
    print('[Pass-behind]', f'enabled={config.USE_PASS_BEHIND_COST}',
          f'weight={config.PASS_BEHIND_WEIGHT}',
          f'margin={config.PASS_BEHIND_MARGIN}')

    print('\n[Scenarios from config.py]')
    for scenario in SCENARIOS.values():
        print(f'  {scenario.name}: motion={scenario.motion}, '
              f'radius={scenario.radius_m:.4f} m, '
              f'speed={scenario.speed_mps:.4f} m/s, '
              f'duration={scenario.recommended_duration_s:.2f} s')

    print('\n[Methods from config.py]')
    for method in METHODS.values():
        print(f'  {method.name}: prediction={method.prediction_policy}, '
              f'preference={method.preference_mode}, '
              f'risk_weights={method.risk_weights_m}')
    print('=' * 78)


if __name__ == '__main__':
    main()
