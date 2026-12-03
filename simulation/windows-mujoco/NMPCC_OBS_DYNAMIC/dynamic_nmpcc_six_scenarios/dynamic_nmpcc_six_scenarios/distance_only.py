"""이전 코드와의 호환을 위한 핵심 수식 재수출 모듈.

새 코드와 수식 공부에는 :mod:`core_nmpcc_equations`를 직접 사용한다.
기존 파일들이 ``from distance_only import ...``를 사용하고 있으므로 실행을
깨뜨리지 않기 위해 같은 함수 이름을 여기에서 다시 내보낸다.
"""
from core_nmpcc_equations import (
    arm_cost_ca,
    arm_cost_held_ca,
    arm_diagnostics_ca,
    arm_diagnostics_np,
    clip_ca,
    point_risk_ca,
    static_preference_ca,
)

__all__ = [
    "clip_ca",
    "static_preference_ca",
    "point_risk_ca",
    "arm_diagnostics_ca",
    "arm_diagnostics_np",
    "arm_cost_ca",
    "arm_cost_held_ca",
]
