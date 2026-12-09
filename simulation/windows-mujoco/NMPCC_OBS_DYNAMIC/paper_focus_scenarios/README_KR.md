# 동적 장애물 핵심 시나리오 실행 패키지

이 폴더는 기존 코드를 훼손하지 않고 S4·S5·S6를 우선 실행하고, 각 run의 안전거리·예측오차·추종·협력·solver·토크·목적함수 그래프를 자동 생성한다.

## 지금 우선 볼 세 시나리오

| 시나리오 | 장애물 | 연구 질문 | 권장 관찰 |
|---|---|---|---|
| S4_LARGE_FAST | 반경 0.12 m, 0.145 m/s 등속 | 크고 빠른 결정론적 최악 조건에서 회피 가능한가 | 최소 표면거리, target error, torque |
| S5_STOP_AND_GO | 반경 0.08 m, 0.16 m/s, 2.2 s 이동 후 1.5 s 정지·재출발 | CV 예측이 틀릴 때 과도 회피·재반응이 생기는가 | prediction error, Dpref, 재출발 직후 torque |
| S6_RANDOM_MONTE_CARLO | 반경 U(0.05,0.12), 속도 U(0.065,0.25), 0.5 s마다 가속도 U(-0.15,0.15) | 무작위 episode에서 안전성과 solver 성공률이 유지되는가 | seed별 실패율, clearance 5% 분위수, fallback |

S6는 임의 3차원 방향으로 날아오는 물체가 아니다. 두 팔 경로 사이의 고정 횡단축에서 반경·초기속도·횡 offset·축방향 가속도만 무작위화한다.

## 목적함수 핵심값

- `D_SAFE=0.070 m`, `D_INFLUENCE=0.240 m`
- 정적 선호거리: `0.192 m`
- 동적 선호거리 상한: `0.230 m`
- 동적 증가 여유가 0.038 m뿐이므로 위험도가 크면 Dpref가 쉽게 포화된다.
- `N=7`, `dt=0.05 s`, 예측시간 0.35 s
- MuJoCo 0.002 s, `SOLVE_EVERY=8`, solve 요청주기 0.016 s
- hard safety constraint는 꺼져 있고 soft cost만 사용한다.
- 장애물은 실제 MuJoCo collision geom이 아니라 분석/목적함수용 구형 모델이다.

## 바로 MuJoCo 창으로 보기

PowerShell에서:

```powershell
cd C:\Users\유지수\Desktop\Games\VSstudio_codeFiles\RoboticArm\NMPCC_OBS_DYNAMIC\paper_focus_scenarios
.\run_viewer.ps1 -Scenario S5_STOP_AND_GO
.\run_viewer.ps1 -Scenario S6_RANDOM_MONTE_CARLO -Seed 20261003
```

기본 방법은 수렴성이 상대적으로 나은 `M4_NO_RV_ABLATION`이다. `M5_HORIZON_RISK`는 진단 목적으로만 사용하고, 장시간 실험 기본값으로 사용하지 않는다.

## 시간이 부족할 때

S4·S5·S6를 짧게 한 번씩 실행한다.

```powershell
$project = 'C:\Users\유지수\Desktop\Games\VSstudio_codeFiles\RoboticArm\NMPCC_OBS_DYNAMIC'
& "$project\.venv\Scripts\python.exe" "$project\paper_focus_scenarios\run_focus_experiments.py" --preset quick
```

## 최소 논문 비교

S4·S5·S6에서 M2(정적 Dpref)와 M4(동적 Rd+TTC Dpref)를 동일 조건으로 비교한다.

```powershell
& "$project\.venv\Scripts\python.exe" "$project\paper_focus_scenarios\run_focus_experiments.py" --preset focused --keep-going
```

## 생성 파일

각 run의 `analysis` 폴더에 다음이 저장된다.

1. `01_safety_clearance.png`: 양팔 최소 표면거리, Dsafe, Dinfluence, Dpref
2. `02_obstacle_prediction.png`: 장애물 위치·속도·CV 예측오차
3. `03_task_cooperation.png`: 양팔 목표오차·상대 위치/속도오차
4. `04_solver_health.png`: solve time, 16 ms deadline, 실패 누적
5. `05_control_effort.png`: torque, delta torque, qdot
6. `06_state_bound_margins.png`: 관절/속도 경계 여유
7. `07_cost_breakdown.png`: 목적함수 항별 평균 기여도
8. `diagnosis.md`: 실패 시점 상태 자동 표

전체 결과 루트에는 `focus_metrics.csv`가 생성된다.

## 해석 주의

- `termination=completed`가 아닌 run의 안전거리만 보고 성공으로 해석하지 않는다.
- `solver_success_rate`, `fallback_ratio`, `deadline_miss_ratio`를 안전 지표와 함께 본다.
- 5초 미만 run에서 `task_completion_time=null`인 것은 실패가 아니라 관찰시간 부족일 수 있다.
- S6의 한 seed 결과를 일반화하지 말고 paired seeds로 반복한다.
