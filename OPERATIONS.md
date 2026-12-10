# 측정·보정·단독 실행 안내

이 문서는 통합 임무를 실행하기 전에 필요한 지상 확인과 별도 실험을 정리합니다. 모든 명령은 저장소 루트에서 실행합니다. 영상에 아무것도 보이지 않는 것만으로 통로가 비었다고 판단할 수 없습니다. 전방 ToF는 측면·상방·유리·낮은 물체를 충분히 확인하지 못합니다.

## 지상 센서 진단

```powershell
python scene_runtime.py --host 192.168.10.1 --diagnostics
```

이 모드는 이륙·이동 명령 없이 영상, 상태 텔레메트리와 전방 ToF를 기록합니다. 정지한 큰 표적을 전방 50, 80, 100cm에 두고 각 거리에서 터미널 `b`+Enter로 측정을 시작하고 약 5초 뒤 `e`+Enter로 끝냅니다. `q`+Enter로 종료합니다. `8190`/`8191`/`8192` 또는 무효 응답은 빈 공간의 증거가 아닙니다. 출력된 JSONL 로그 경로로 오프라인 보고를 만듭니다.

```powershell
python measurement_report.py "logs\mission_REPLACE.jsonl" --measurement 1 --expected-path-cm 0 --expected-yaw-deg 0
```

정지 측정은 센서 편차와 드리프트를 보여 주지만, 비행 중 속도 축·거리 정확도를 검증하지는 않습니다. 텔레메트리 시간은 로컬 수신 기준이며 영상 디코드 시각은 실제 노출 시각이 아닙니다.

## 원본 영상 프레임과 문 모델 확인

```powershell
python scene_runtime.py --host 192.168.10.1 --snapshot-dir .\captures
python camera_capture.py --host 192.168.10.1 --output .\captures
```

첫 명령은 지상 미리보기에서 터미널 `s`+Enter를 누를 때마다 원본 PNG와 메타데이터를 하나씩 저장합니다. `--snapshot-dir`와 `--arm`은 함께 사용할 수 없습니다. 두 번째 명령은 카메라 창에서 Space/S로 원본 이미지를 저장하고 Q/Esc로 종료합니다. 닫힌 문, 열린 문, 창문·거울, 사람이 일부를 가린 문을 서로 다른 거리에서 확인하세요. 저장한 이미지는 자동으로 정답 라벨이 붙지 않습니다.

기본 모델 `models/best_scene_door_state.pt`는 `people`, `door`, `doorway`, `window`, `mirror`와 문 상태 보조 판별기를 포함합니다. `door_state.py`가 보조 판별기를 읽습니다. `doorway` 탐지라도 판별기가 닫힌 문이라고 확신하면 후보에서 제외합니다. 보조 판별기가 없거나 읽지 못하면 탐지 결과만 사용합니다. `models/backup/doorway_seg_yolo26n.pt`는 이전 장면 모델이고, `models/backup/doorway_detection.pt`와 `models/yolov8n.pt`는 복도 단독 실행기의 이전 문·사람 모델입니다. 모델에는 일반 가구를 탐지하는 클래스가 없습니다.

## 사람 접근 보정

`fusion_calibration.template.json`은 입력 양식이며 예시값은 측정값이 아닙니다. 실제 측정 결과를 별도 `fusion_calibration.json`에 기록합니다.

1. 정지한 표적을 70~120cm의 여러 거리에서 측정해 ToF 빔이 영상에서 차지하는 보수적인 `beam_rect`를 정합니다. 장착·렌즈·해상도가 바뀌면 다시 측정합니다.
2. 실제 거리와 ToF 오차 상한(`range_error_cm`), 센서에서 기체 앞쪽 끝까지 길이(`front_extent_cm`)를 측정합니다.
3. 사람이 없는 통제 공간에서 저속 RC 명령의 속도·제동 거리 상한(`max_speed_cm_s`, `stopping_distance_cm`)과 영상 지연 상한(`transport_latency_s`)을 확인합니다.
4. 텔레메트리 속도 축·부호와 실제 이동을 비교해 `telemetry_scale_cm_s`를 정합니다. 구현은 `vgx` 전방(+), `vgy` 오른쪽(+), `yaw` 시계 방향(+)을 가정합니다.
5. `evidence`에 측정 파일·날짜·조건을 남깁니다. `verified`는 사용자 확인 표시이며 물리적 안전 인증은 아닙니다.

보정 파일을 생략하고 `--arm`을 사용하면 코드가 기본 추정값으로 실행하며 경고를 출력합니다. 카메라와 ToF의 정합, 속도, 제동 거리, 복귀 위치는 실측 없이 보증되지 않습니다. 먼저 같은 파일로 지상 미리보기를 확인하세요.

```powershell
python classroom_fusion_runtime.py --host 192.168.10.1 --fusion-calibration fusion_calibration.json
python classroom_fusion_runtime.py --host 192.168.10.1 --fusion-calibration fusion_calibration.json --arm
```

교실 단독 실행은 이륙 후 사람을 탐색해 접근하고 `EXIT`를 표시한 뒤 기록 경로로 돌아옵니다. 복귀 위치는 속도 적분에 따른 추정값입니다. 최종 접근의 기본 `30cm`는 ToF 센서 값이며 실제 얼굴·기체 간 거리는 아닙니다. 영상·ToF 불일치, 사람 소실, 텔레메트리 지연 또는 높이 제한 초과 시 이동을 중단하고 현 위치 착륙을 시도합니다. 통신 단절 뒤 제어는 보장할 수 없습니다.

## 근거리 사람·행렬 신호 단독 확인

```powershell
python classroom_person_runtime.py --host 192.168.10.1 --signal-only
python classroom_person_runtime.py --host 192.168.10.1 --arm --approach-limit-cm 60
```

`--signal-only`는 지상에서 사람 한 명을 연속된 새 프레임 세 장으로 확인한 뒤 `EXIT` 표시를 확인합니다. 비행 모드는 별도 승인 후 20cm 단위의 짧은 명령으로 접근·복귀합니다. 참가자는 끝까지 정지해야 합니다. 복귀는 명령 기록의 역순이며 정확한 위치 측정이 아닙니다. 단독 실행기의 수동 승인은 통합 임무의 `--auto-approve` 옵션과 별개입니다.
