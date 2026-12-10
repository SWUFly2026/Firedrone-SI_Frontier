# Firedrone-SI프론티어

SI프론티어 프로젝트의 기준 버전은 Firedrone의 premain 4.4입니다. 원본 커밋과 모델 정보는 [기준 버전 기록](docs/BASELINE.md), 파일 배치는 [저장소 구성](docs/REPOSITORY.md)을 참고하세요.

분리 시 기존 테스트 결과는 **567 passed, 19 failed**입니다. 실패 항목이 있는 기준 버전이며, 상세 범위는 [검증 기록](docs/VALIDATION.md)에 남겼습니다.

## 설치

```powershell
git lfs install
git lfs checkout
python -m pip install -r requirements.txt
```

새로 clone한 환경에서 Depth 모델이 포인터로만 남았다면 `git lfs pull`로 원본을 받으세요. Python 패키지 버전은 원본을 유지했으며, 별도 가상환경 사용을 권장합니다.

복도에서 열린 문을 찾아 교실에 진입하고, 사람을 탐색해 `EXIT`를 표시한 뒤 기록한 경로와 출구 정렬을 이용해 이륙 지점으로 돌아오는 드론 임무 코드입니다. 진입·복귀 위치는 명령과 텔레메트리로 추정하며, 실제 문 통과나 장애물 없는 공간을 보증하지 않습니다.

## 실행

저장소 루트에서 실행합니다. `--arm`을 빼면 영상과 탐지만 확인하며 이륙하지 않습니다.

```powershell
python rescue_mission.py --host 192.168.10.1
python rescue_mission.py --host 192.168.10.1 --arm --visual-clearance
python rescue_mission.py --host 192.168.10.1 --arm --visual-clearance --auto-approve
```

기본값은 단계마다 수동 승인입니다. 터미널에서는 Enter(승인), `n`+Enter(건너뜀), `l`/`q`+Enter(중단·착륙)를 사용합니다. 영상 창에서는 Enter, N, L/Q를 누릅니다. 승인 요청은 15초 후 거절됩니다. `--auto-approve`는 통합 임무의 복도·교실 단계 승인을 입력 없이 통과시키며, 영상·센서·배터리 검사와 L/Q 중단은 계속 적용됩니다. 사람이 확인하던 천장, 측면 경로, 문 통과 공간, 참가자 상태는 자동으로 검증되지 않으므로 비행 전에 현장을 확인해야 합니다.

## 임무 흐름

1. `corridor_runtime.py`: 이륙 후 목표 높이를 맞추고 복도에서 오른쪽의 열린 문을 찾습니다. 문을 정렬하고 한 번에 교실로 진입합니다. 복도에서 사람을 먼저 찾으면 교실 진입 없이 사람 접근 단계로 전환합니다.
2. `classroom_fusion_runtime.py`: 교실을 돌며 사람을 찾고 영상·전방 ToF로 접근한 뒤 최종 거리에서 `EXIT`를 표시합니다. 사람이 보이지 않으면 설정된 횟수만큼 재탐색합니다.
3. 기록 경로를 따라 돌아와 열린 출구를 다시 찾고 중앙 정렬을 확인합니다. 새로운 영상·ToF 확인 후 복도를 지나 이륙 지점의 추정 위치에서 착륙합니다. 출구를 확인하지 못하면 추정 위치만으로 문을 통과하지 않습니다.

`rescue_mission.py`가 한 연결과 한 모델로 전체 임무를 실행합니다. 기본 모델은 `models/best_scene_door_state.pt`이며 사람·문·문틀·창문·거울을 탐지하고 문 열림/닫힘을 보조 판별합니다. `--no-door-state`로 보조 판별을 끌 수 있습니다. 이전 모델은 `models/backup/`에 보관합니다.

복도 단계에서 영상 프레임이 1초 이상 갱신되지 않을 때만 제자리에서 최대 3초 동안 새 영상과 AI 결과를 기다립니다. 회복되면 이동 전 검사부터 다시 시작하고, 교실 진입 직전이었다면 열린 문의 중앙 정렬도 다시 확인합니다. 세 번까지 복구를 시도하며 회복되지 않거나 반복되면 중단·착륙합니다. 영상이 정상일 때는 추가 대기가 없습니다.

주요 옵션은 `--takeoff-height-cm`(기본 150), `--room-entry-cm`(기본 200), `--align-mode`(기본 `strafe`), `--search-height-cm`(기본 0: 진입 후 높이 유지), `--final-standoff-cm`(기본 30), `--min-battery`(기본 70), `--no-corridor-return`입니다. `--no-door-return`은 `--no-corridor-return`과 함께 써야 합니다. `python rescue_mission.py --help`에서 전체 옵션을 볼 수 있습니다.

## 코드와 검증

| 파일 | 역할 |
|---|---|
| `rescue_mission.py` | 통합 임무 실행과 단계 전환 |
| `corridor_runtime.py` | 복도 탐색·문 진입, 단독 실행 가능 |
| `classroom_fusion_runtime.py` | 교실 탐색·접근·복귀, 단독 실행 가능 |
| `classroom_person_runtime.py` | 근거리 사람·`EXIT` 신호 실험, 단독 실행 가능 |
| `scene_runtime.py` | 장면 인식·영상·센서 공통 런타임과 지상 진단 |
| `door_alignment.py`, `exit_guidance.py`, `aperture_guard.py` | 문 정렬·출구 탐색·개구부 검사 |
| `person_fusion.py`, `far_approach.py`, `final_approach.py`, `fusion_control.py`, `fusion_route.py` | 사람 접근과 추정 경로 복귀 |
| `sensor_diagnostics.py`, `measurement_report.py`, `camera_capture.py` | 측정·오프라인 보고·원본 이미지 수집 |

```powershell
python -m pytest tests -q
```

측정, 보정 파일 작성, 지상 진단, 단독 실행기 사용법과 모델의 한계는 [OPERATIONS.md](OPERATIONS.md)에 있습니다. `logs/`와 촬영 결과는 로컬에 남으며 Git에 포함되지 않습니다.
