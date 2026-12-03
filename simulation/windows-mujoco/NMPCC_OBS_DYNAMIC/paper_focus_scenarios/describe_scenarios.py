"""현재 6개 시나리오와 목적함수 핵심 파라미터를 출력한다."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))

from benchmark_scenarios import METHODS, SCENARIOS  # noqa: E402
from config import *  # noqa: F403,E402


def main():
    static_pref = min(max(D_SAFE + D_PREF_BASE_MARGIN + D_PREF_RHO_MARGIN * RHO_OBS,
                          D_PREF_MIN), STATIC_PREF_CAP)
    print("[Core distances]")
    print(f"Dsafe={D_SAFE:.3f} m, Dinfluence={D_INFLUENCE:.3f} m")
    print(f"Dstatic={static_pref:.3f} m, Dpref cap={D_PREF_MAX:.3f} m")
    print(f"dynamic headroom={D_PREF_MAX-static_pref:.3f} m")
    print(f"horizon={MPC_N} x {MPC_DT:.3f} s = {MPC_N*MPC_DT:.3f} s")
    print(f"solve request period=SOLVE_EVERY({SOLVE_EVERY}) x MuJoCo dt")
    print("\n[Scenarios]")
    for item in SCENARIOS.values():
        print(f"- {item.name}: {item.description}; motion={item.motion}; T={item.recommended_duration_s:.1f}s")
    print("\n[Methods]")
    for item in METHODS.values():
        print(f"- {item.name}: {item.description}; prediction={item.prediction_policy}; preference={item.preference_mode}; risk weights={item.risk_weights_m}")


if __name__ == "__main__":
    main()
