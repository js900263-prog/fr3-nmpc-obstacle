"""CBF-Guided MPC 논문의 결정론적 동적 장애물 시나리오 전용 실행기.

원 논문에서 보존하는 조건
-------------------------
* small obstacle: 10 x 10 x 10 cm, circumscribed-sphere radius 0.0866 m
* large obstacle: 22 x 32 x 6 cm, circumscribed-sphere radius 0.1965 m
* obstacle speed: 0.065 m/s (slow) or 0.145 m/s (fast)
* motion: constant velocity along the transverse Y direction

현재 프로젝트에 맞춰 유지하는 조건
---------------------------------
* dual Franka 시작점/목표점과 torque-level NMPCC 목적함수
* 현재 horizon, prediction interval, safety/preferred-clearance parameters
* 장애물은 두 팔의 nominal path를 +Y 방향으로 한 번 횡단

중요: 이 파일은 논문의 CBF 제약식을 구현하지 않는다. 논문의 장애물 시나리오를
현재 cost-based dynamic NMPCC에 입력하여 성능을 비교하기 위한 실행기다.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import config

CASE_ORDER = config.PAPER_CASE_ORDER
PAPER_CASE_DATA = config.PAPER_CASE_DATA
PAPER_PRE_CROSS_MARGIN_M = config.PAPER_PRE_CROSS_MARGIN_M
PAPER_POST_CROSS_MARGIN_M = config.PAPER_POST_CROSS_MARGIN_M


def build_parser() -> argparse.ArgumentParser:
    """논문 2x2 시나리오 전용 옵션과 config 기반 기본값을 정의한다."""
    parser = argparse.ArgumentParser(
        description="CBF-Guided MPC 논문의 크기 x 속도 결정론적 시나리오를 현재 dual-arm NMPCC로 실행")
    parser.add_argument("--case", choices=(*CASE_ORDER, "ALL"), default="B1_SMALL_SLOW",
                        help="단일 조건 또는 네 조건 전체 직렬 실행")
    parser.add_argument("--method",
                        choices=("M1_CURRENT_SNAPSHOT", "M2_CV_STATIC_PREF",
                                 "M3_V3_FULL_HELD", "M4_NO_RV_ABLATION",
                                 "M5_HORIZON_RISK"),
                        default="M3_V3_FULL_HELD",
                        help="현재 프로젝트의 비교 제어방법; 기본값은 실솔버 검증이 완료된 M3")
    parser.add_argument("--xml", default=None, help="dual Panda MuJoCo XML 경로; 생략 시 자동 탐색")
    parser.add_argument("--headless", action="store_true", help="MuJoCo 창 없이 실행")
    parser.add_argument("--no-plots", action="store_true", help="실행 후 그래프 생성을 생략")
    parser.add_argument("--geometry", choices=("surface", "center"), default="surface")
    parser.add_argument("--no-direction-bias", action="store_true",
                        help="장애물 뒤쪽(-v_obs) 선호비용을 끄고 대칭 거리비용만 사용")
    parser.add_argument("--direction-weight", type=float, default=config.PASS_BEHIND_WEIGHT,
                        help="pass-behind 비용 상대 가중치; 권장 탐색 0.02~0.10")
    parser.add_argument("--direction-margin", type=float, default=config.PASS_BEHIND_MARGIN,
                        help="장애물 뒤쪽 진행축 여유 [m]")
    parser.add_argument("--z-offset", type=float, default=config.PAPER_Z_OFFSET_M,
                        help="nominal 교차 높이에서 장애물 중심 Z 오프셋 [m]; 생략 시 박스 상단 정렬")
    parser.add_argument("--seconds", type=float, default=None,
                        help="실행시간 덮어쓰기; 생략 시 slow=19 s, fast=8~9 s")
    parser.add_argument("--horizon", type=int, default=config.PAPER_MPC_N,
                        help="MPC horizon N; 논문 전용 기본값 10")
    parser.add_argument("--mpc-dt", type=float, default=config.PAPER_MPC_DT,
                        help="예측 간격 [s]; 기본 horizon 시간 10x0.07=0.70 s")
    parser.add_argument("--output-root", default=None,
                        help="결과 루트; 생략 시 My_simulation_results/CBF_GUIDED_MPC_PAPER_2X2")
    parser.add_argument("--check-model", action="store_true",
                        help="XML/mesh/joint/actuator만 확인하고 시뮬레이션하지 않음")
    parser.add_argument("--list", action="store_true", help="네 조건과 실행 명령을 출력")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def print_cases() -> None:
    """실행 가능한 네 가지 크기-속도 조합과 예제 명령을 출력한다."""
    print("\n[CBF-Guided MPC paper-derived deterministic cases]")
    for name in CASE_ORDER:
        item = PAPER_CASE_DATA[name]
        dims_cm = tuple(int(round(value * 100.0)) for value in item["dimensions_m"])
        print(f"  {name}: size={dims_cm[0]}x{dims_cm[1]}x{dims_cm[2]} cm, "
              f"R_o={item['radius_m']:.4f} m, v={item['speed_mps']:.3f} m/s, "
              "motion=constant +Y transverse sweep")
    print("\n[Examples]")
    print("  python run_cbf_guided_mpc_paper_scenarios.py --case B1_SMALL_SLOW")
    print("  python run_cbf_guided_mpc_paper_scenarios.py --case B4_LARGE_FAST")
    print("  python run_cbf_guided_mpc_paper_scenarios.py --case ALL --headless")


def register_case(case_name: str):
    """config의 논문 케이스를 공통 ScenarioSpec 레지스트리에 임시 등록한다."""
    from benchmark_scenarios import SCENARIOS, ScenarioSpec

    item = PAPER_CASE_DATA[case_name]
    dims = item["dimensions_m"]
    description = (
        f"CBF-Guided MPC paper: cuboid {dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f} m, "
        f"R_o={item['radius_m']:.4f} m, constant transverse speed={item['speed_mps']:.3f} m/s")
    scenario_name = f"CBF_{case_name}"
    SCENARIOS[scenario_name] = ScenarioSpec(
        name=scenario_name,
        description=description,
        motion="constant_velocity",
        speed_mps=item["speed_mps"],
        radius_m=item["radius_m"],
        recommended_duration_s=item["duration_s"],
        seed=20240522,
    )
    return scenario_name


def default_output_root() -> Path:
    """논문 시나리오 결과의 기본 저장 루트를 결정한다."""
    from project_paths import find_project_root

    project = find_project_root(Path(__file__).resolve())
    if project is None:
        project = Path(__file__).resolve().parent
    return project / "My_simulation_results" / "CBF_GUIDED_MPC_PAPER_2X2"


def install_paper_obstacle_mapping(run_step3, case_name: str,
                                   z_offset_override: float | None = None) -> float:
    """논문 장애물 치수를 dual-Franka 작업공간에 보존적으로 매핑한다.

    구형 proxy의 윗면이 실제 cuboid 윗면과 같아지도록 중심을 아래로 옮긴다.
    진입/이탈 margin은 비대칭으로 두어 큰 장애물이 종료 후 목표점의
    D_INFLUENCE 영역을 계속 점유하지 않게 한다.
    """
    base_class = run_step3.BenchmarkObstacle
    item = PAPER_CASE_DATA[case_name]
    z_offset_m = (0.5 * item["vertical_size_m"] - item["radius_m"]
                  if z_offset_override is None else float(z_offset_override))
    symmetric_margin = 0.5 * (PAPER_PRE_CROSS_MARGIN_M + PAPER_POST_CROSS_MARGIN_M)
    forward_shift = 0.5 * (PAPER_POST_CROSS_MARGIN_M - PAPER_PRE_CROSS_MARGIN_M)

    class PaperMappedObstacle(base_class):
        """논문 cuboid 치수와 비대칭 횡단구간을 공통 장애물 모델에 덧씌운다."""

        def __init__(self, spec, cross_left, cross_right, extra_m=0.0,
                     simulation_duration_s=None, prediction_padding_s=1.0):
            """기본 횡단 궤적을 만든 뒤 중심/Z 위치와 시각화 박스 크기를 보정한다."""
            super().__init__(
                spec, cross_left, cross_right,
                extra_m=symmetric_margin,
                simulation_duration_s=simulation_duration_s,
                prediction_padding_s=prediction_padding_s,
            )
            shift = forward_shift * self.axis
            shift[2] += z_offset_m
            self.center = self.center + shift
            self.start = self.start + shift
            self.end = self.end + shift
            length_m, height_m, width_m = item["dimensions_m"]
            # MuJoCo BOX half-size order는 world x/y/z. 진행방향(+Y) 두께는 width,
            # 수직축(Z)은 논문에서 명시한 height를 사용한다.
            self.visual_half_size_m = (
                0.5 * length_m, 0.5 * width_m, 0.5 * height_m)

    run_step3.BenchmarkObstacle = PaperMappedObstacle
    return z_offset_m


def run_worker(args: argparse.Namespace) -> None:
    """한 논문 케이스를 공통 run_step3 실행기로 전달한다."""
    scenario_name = register_case(args.case)
    item = PAPER_CASE_DATA[args.case]

    config.USE_PASS_BEHIND_COST = not args.no_direction_bias
    config.PASS_BEHIND_WEIGHT = args.direction_weight
    config.PASS_BEHIND_MARGIN = args.direction_margin
    import run_step3
    z_offset_m = install_paper_obstacle_mapping(run_step3, args.case, args.z_offset)

    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else default_output_root()
    weight_tag = f"{args.direction_weight:.3f}".replace(".", "p")
    direction_tag = "symmetric" if args.no_direction_bias else f"pass_behind_w{weight_tag}"
    output = output_root / f"{args.case}__{args.method}__{args.geometry}__{direction_tag}"

    forwarded = [
        "run_step3.py",
        "--scenario", scenario_name,
        "--method", args.method,
        "--geometry", args.geometry,
        "--seconds", str(args.seconds if args.seconds is not None else item["duration_s"]),
        "--horizon", str(args.horizon if args.horizon is not None else config.MPC_N),
        "--mpc-dt", str(args.mpc_dt if args.mpc_dt is not None else config.MPC_DT),
        "--output", str(output),
    ]
    if args.xml:
        forwarded += ["--xml", args.xml]
    if args.headless:
        forwarded.append("--headless")
    if args.no_plots:
        forwarded.append("--no-plots")
    if args.check_model:
        forwarded.append("--check-model")

    print("\n" + "=" * 78)
    print(f"[Paper case] {args.case}")
    print(f"[Obstacle] dimensions={item['dimensions_m']} m | R_o={item['radius_m']:.4f} m "
          f"| v={item['speed_mps']:.3f} m/s | deterministic constant velocity")
    print(f"[Workspace mapping] +Y sweep | pre={PAPER_PRE_CROSS_MARGIN_M:.2f} m "
          f"| post={PAPER_POST_CROSS_MARGIN_M:.2f} m | z-offset={z_offset_m:.4f} m")
    print(f"[Controller] {args.method} | current dual-arm NMPCC (not paper CBF constraints)")
    print(f"[Directional avoidance] pass-behind={not args.no_direction_bias} "
          f"| weight={config.PASS_BEHIND_WEIGHT:.3f} | margin={config.PASS_BEHIND_MARGIN:.3f} m")
    print(f"[Output] {output}")
    print("=" * 78, flush=True)
    old_argv = sys.argv
    try:
        sys.argv = forwarded
        run_step3.main()
    finally:
        sys.argv = old_argv


def worker_command(args: argparse.Namespace, case_name: str) -> list[str]:
    """ALL 실행 시 케이스별 독립 Python process 명령을 만든다."""
    command = [sys.executable, str(Path(__file__).resolve()), "--_worker", "--case", case_name,
               "--method", args.method, "--geometry", args.geometry]
    if args.xml:
        command += ["--xml", args.xml]
    if args.headless:
        command.append("--headless")
    if args.no_plots:
        command.append("--no-plots")
    if args.no_direction_bias:
        command.append("--no-direction-bias")
    command += ["--direction-weight", str(args.direction_weight),
                "--direction-margin", str(args.direction_margin)]
    if args.z_offset is not None:
        command += ["--z-offset", str(args.z_offset)]
    if args.seconds is not None:
        command += ["--seconds", str(args.seconds)]
    if args.horizon is not None:
        command += ["--horizon", str(args.horizon)]
    if args.mpc_dt is not None:
        command += ["--mpc-dt", str(args.mpc_dt)]
    if args.output_root:
        command += ["--output-root", args.output_root]
    if args.check_model:
        command.append("--check-model")
    return command


def main() -> None:
    """인자를 검증하고 단일 worker 또는 네 케이스 순차 실행을 시작한다."""
    args = build_parser().parse_args()
    if args.list:
        print_cases()
        return
    if args.seconds is not None and args.seconds <= 0:
        raise SystemExit("--seconds must be positive")
    if args.horizon is not None and args.horizon < 1:
        raise SystemExit("--horizon must be at least 1")
    if args.mpc_dt is not None and args.mpc_dt <= 0:
        raise SystemExit("--mpc-dt must be positive")
    if args.direction_weight < 0 or args.direction_margin < 0:
        raise SystemExit("direction weight and margin must be nonnegative")

    if args._worker:
        if args.case == "ALL":
            raise SystemExit("internal worker requires a single case")
        run_worker(args)
        return

    selected = CASE_ORDER if args.case == "ALL" else (args.case,)
    for case_name in selected:
        subprocess.run(worker_command(args, case_name), check=True, cwd=Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
