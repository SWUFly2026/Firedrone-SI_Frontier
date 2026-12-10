# 저장소 구성

모든 실행 명령은 저장소 루트에서 실행합니다. 기존 import와 상대 경로를 보존하기 위해 실행 Python 파일은 루트에 유지합니다.

| 위치 | 용도 |
|---|---|
| `rescue_mission.py` | 통합 임무 진입점 |
| `corridor_runtime.py`, `classroom_fusion_runtime.py`, `classroom_person_runtime.py` | 단계별 실행기 |
| 루트의 나머지 Python 모듈 | 인식, 센서, 정렬, 접근, 복귀, 진단 공통 코드 |
| `drone/` | 드론 제어 |
| `models/` | 기준 모델과 Depth 설정 |
| `models/backup/` | 기존 단독 실행기에서도 사용하는 이전 모델 |
| `tests/` | 기존 자동 테스트 |
| `docs/` | 기준 버전과 저장소 구성 기록 |
| `OPERATIONS.md` | 측정·보정·단독 실행 안내 |
| `fusion_calibration.template.json` | 현장 보정값 입력 양식 |
| `logs/`, `flight_logs/`, `captures/`, `test_reports/` | 로컬 생성 결과; 새 파일은 Git 추적 제외 |

실측 보정값은 `fusion_calibration.json`에 저장하고 Git에는 포함하지 않습니다. 모델 백업은 기존 실행기가 참조할 수 있으므로 일괄 삭제하지 않습니다.

## 개발과 검증

```powershell
git switch chore/repository-cleanup
python -m pytest tests -q
git lfs fsck
```

기준 버전의 파일은 `git show baseline/premain4.4:파일경로`로 확인할 수 있습니다. 실행 코드 구조를 바꾸는 후속 작업은 별도 브랜치에서 진행하고, 파일 이동 시 import, 모델 경로, 로그 출력 경로와 CLI를 함께 확인하세요.
