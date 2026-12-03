# Dual-arm NMPCC: 6개 동적 장애물 비교 실험 코드

이 폴더는 기존 torque-level dual Franka NMPCC의 목적함수를 유지하면서,
장애물 크기·속도·비정상 운동·무작위성을 6개 시나리오로 제한해 비교하도록 만든 실행본이다.

> 중요한 범위: 현재 구현은 **soft obstacle cost 기반 NMPCC**이다.
> `config.py`의 `USE_HARD_SAFETY_CONSTRAINT=False`가 기본이므로 CBF 또는 hard safety를
> 구현했다고 해석하면 안 된다. CBF는 다음 연구 단계의 하위 safety filter 후보이다.

## 1. 고정된 제어 조건

- `D_SAFE = 0.070 m`, `D_INFLUENCE = 0.240 m`
- 기본 horizon `N=7`, prediction interval `dt=0.05 s`, 총 0.35 s
- 제어 solve 호출 주기: MuJoCo timestep의 `SOLVE_EVERY` 배
- 표면 거리 모드: 장애물 반경 + 링크 대표점 등가 반경을 중심거리에서 차감
- 목적함수 weight `w_pref=1`: 위험도는 선호거리 `Dpref`만 변화시킴
- solver: CasADi + IPOPT, 해/제약/유한성 검사 후 첫 토크만 적용

## 2. 시나리오 6개

| ID | 반경 | 초기속도 | 운동 | 목적 |
|---|---:|---:|---|---|
| S1_SMALL_SLOW | 0.05 m | 0.065 m/s | 등속 | 작은·느린 기준 |
| S2_SMALL_FAST | 0.05 m | 0.145 m/s | 등속 | 속도 효과 |
| S3_LARGE_SLOW | 0.12 m | 0.065 m/s | 등속 | 크기 효과 |
| S4_LARGE_FAST | 0.12 m | 0.145 m/s | 등속 | 가장 어려운 2x2 조건 |
| S5_STOP_AND_GO | 0.08 m | 0.16 m/s | 2.2 s 이동, 1.5 s 정지, 재출발 | CV 예측 불일치 |
| S6_RANDOM_MONTE_CARLO | U(0.05,0.12) m | U(0.065,0.25) m/s | 0.5 s마다 가속도 U(-0.15,0.15) m/s² | 강건성·통계 |

S6는 추가로 횡방향 위치 offset을 `U(-0.05, 0.05) m`에서 표본화하고 속도를
`[0, 0.30] m/s`로 제한한다. 위치와 속도를 매 simulation step 독립적으로 뽑지 않는다.
한 episode의 파라미터와 구간 가속도를 seed로 먼저 고정하므로 실제 연속 운동이며 재현 가능하다.

## 3. 비교 방법 5개

| 방법 | 장애물 horizon | 선호거리 |
|---|---|---|
| M1_CURRENT_SNAPSHOT | 현재 위치를 반복, 속도 0 가정 | 정적 |
| M2_CV_STATIC_PREF | 현재 위치·속도 등속 예측 | 정적 |
| M3_V3_FULL_HELD | 등속 예측 | 현재 `Rd+Rv+RTTC`를 solve 동안 고정 |
| M4_NO_RV_ABLATION | 등속 예측 | 현재 `Rd+RTTC`, `Rv=0` |
| M5_HORIZON_RISK | 등속 예측 | 후보 상태별 각 stage에서 `Rd+RTTC` 재계산 |

M1→M2는 미래 위치의 효과, M2→M3는 동적 선호거리의 효과, M3→M4는 `Rv` 중복 여부,
M4→M5는 현재 위험 고정과 horizon 위험 재계산의 차이를 분리한다.

## 4. 파일 역할

- `benchmark_scenarios.py`: 6개 시나리오, 5개 비교방법, 장애물 실제 운동/예측
- `run_step3.py`: MuJoCo 상태 취득 → MPC solve → 첫 토크 적용 → 로그/그림
- `nmpcc.py`: 목적함수, 동역학, 제약, IPOPT solver
- `distance_only.py`: `Rd`, `Rv`, `RTTC`, `Dpref`, obstacle cost
- `run_benchmark_matrix.py`: paired-seed 실험 행렬 실행
- `benchmark_metrics.py`: 안전·추종·협력·입력·예측 지표
- `summarize_benchmark.py`: run CSV를 방법별 평균·표준편차 표로 집계
- `plots.py`: 거리/위험/solver time, 예측 horizon, 목적함수 항별 그림
- `test_*.py`: MuJoCo 없이 실행 가능한 수학·IPOPT·시나리오 테스트

## 5. 실행 순서

프로젝트에서 기존 XML과 mesh를 그대로 사용한다.

```bash
cd dynamic_nmpcc_six_scenarios
python -m pip install -r requirements.txt
python -m unittest test_benchmark_scenarios test_math_and_solver test_project_paths -v
```

Windows 예시:

```powershell
python run_step3.py --xml "..\NMPCC_OBS\assets\dual_panda_same_direction_torque.xml" --list-benchmarks
python run_step3.py --xml "..\NMPCC_OBS\assets\dual_panda_same_direction_torque.xml" --scenario S4_LARGE_FAST --method M5_HORIZON_RISK --geometry surface
```

먼저 6회 smoke test의 명령만 점검한다.

```powershell
python run_benchmark_matrix.py --xml "..\NMPCC_OBS\assets\dual_panda_same_direction_torque.xml" --preset smoke --dry-run
```

그 다음 실제 smoke test:

```powershell
python run_benchmark_matrix.py --xml "..\NMPCC_OBS\assets\dual_panda_same_direction_torque.xml" --preset smoke --keep-going
```

논문용 전체 실험은 결정론 25회(5 scenario x 5 method)와 random 150회
(30 paired seeds x 5 method), 총 175회이다.

```powershell
python run_benchmark_matrix.py --xml "..\NMPCC_OBS\assets\dual_panda_same_direction_torque.xml" --preset paper --random-runs 30 --keep-going
python summarize_benchmark.py benchmark_results_6_scenarios\benchmark_summary.csv
```

기본 batch는 모든 방법을 **직렬 실행**한다. 여러 프로세스를 병렬로 돌리면 CPU 경합 때문에
solver time 비교가 왜곡될 수 있다. PNG가 필요할 때만 `--plots`를 추가한다.

## 6. solver time을 위해 적용한 사항

1. NLP graph는 simulation loop 밖에서 한 번만 생성한다.
2. 장애물 위치/속도 horizon은 고정 차원 parameter로 전달한다.
3. 직전 성공 해와 IPOPT dual multiplier를 warm start로 재사용한다.
4. random 장애물 궤적은 시작 시 knot로 미리 적분하고 실행 중 O(1) 조회한다.
5. batch plot은 기본 비활성화하며, solver 측정은 직렬로 수행한다.
6. solve 실패·비유한 해·제약위반 해는 거부하고 제한적 damping fallback을 기록한다.

단, 계산시간 개선을 “실시간 보장”으로 표현하면 안 된다. 각 장비에서 다음을 반드시 보고한다.

- `solve_time_p50_s`, `solve_time_p95_s`, `solve_time_max_s`
- `deadline_miss_ratio`, `solver_success_rate`, `fallback_ratio`
- CPU/OS/Python/CasADi/IPOPT 버전과 headless 여부

## 7. 해석할 핵심 지표

- 안전: 좌/우 최소 표면 여유거리, `D_SAFE` 위반률/시간, 충돌률, 최소 TTC
- 작업: target error RMS, 최종 오차, completion time, path length, deadlock 비율
- 협력/힘: relative position·velocity RMS, force error RMS
- 부드러움: torque RMS, torque increment RMS, joint velocity RMS
- 예측: 장애물 prediction RMSE/max error
- 계산: solver p50/p95/max, deadline miss, success/fallback 비율

random 시나리오에서는 각 방법이 동일 seed의 동일 장애물 episode를 사용한다. 따라서 가능하면
단순 독립 평균 비교뿐 아니라 seed별 paired difference와 bootstrap confidence interval을 사용한다.

## 8. 다음 연구 단계

이 코드에서 M5까지 검증한 뒤, 하위 계층에 CBF-QP safety filter를 추가하는 것이 자연스럽다.
상위 long-horizon MPC/APF는 회피 방향과 reference path를 만들고, 현재 torque NMPCC는 빠른 추종,
CBF는 `h(x)>=0`을 hard inequality로 지키도록 분리할 수 있다. CBF 비교 시에는 현재 코스트 기반
방법과 동일한 6개 실제 장애물 seed를 그대로 사용해야 공정하다.
