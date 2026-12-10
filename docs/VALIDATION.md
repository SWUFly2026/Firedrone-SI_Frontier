# 분리 시 검증 기록

확인일: 2026-12-10 (Asia/Seoul)

## 원본 보존

초기 커밋 `748f8bc`와 원본 커밋 `5af89b0213534a65cff6eb1681db2eb8a6d1a3b6`의 Git 파일 트리가 동일함을 `git diff --exit-code`로 확인했습니다. Depth 모델은 원본 LFS SHA-256과 일치하며 `git lfs fsck`도 통과했습니다.

정리 브랜치는 README, 문서, Git 제외 규칙과 기존 로그의 추적 여부만 변경합니다. 실행 Python 코드, 테스트, 의존성, 모델 경로와 설정은 변경하지 않습니다.

## 기존 테스트

- 환경: 현재 Windows 로컬 Python 환경; 새 가상환경 설치 검증은 하지 않음
- 명령: `python -m pytest tests -q`
- 결과: **567 passed, 19 failed**, 약 37초

실패 분포:

| 파일 | 실패 수 | 관찰된 실패 범위 |
|---|---:|---|
| `test_aim_alignment.py` | 2 | 횡이동 거리 기대값, 새 추론 대기 시간초과 |
| `test_exit_alignment.py` | 8 | 재정렬 mock 소진, 종료·센서·사람 차단·탐색 기대 동작 |
| `test_final_approach.py` | 1 | 원거리 접근 동작 기대값 |
| `test_person_fusion.py` | 1 | 경로 간격·오래된 텔레메트리 처리 |
| `test_rescue_mission.py` | 5 | 단계 전환 2건, 창 설정 2건, 승인 시간 기본값 1건 |
| `test_safe_commands.py` | 1 | 반복 거절 mock 응답 소진 |
| `test_visual_clearance.py` | 1 | 테스트의 빈 이미지에서 사람 방향 계산 실패 |

관찰 결과만 기록했으며, 코드 결함과 테스트 기대값 불일치의 원인을 개별 확정하지 않았습니다. 기준 버전을 보존하기 위해 실패를 숨기거나 제어 로직을 수정하지 않았습니다. 테스트 실행에서는 실제 드론 연결·이륙·비행 검증을 수행하지 않았습니다.

## 원격 저장소

원격 저장소: https://github.com/SWUFly2026/Firedrone-SI_Frontier

사용자가 만든 공개 저장소에 공개 업로드 승인을 받고 `main`과 `baseline/premain4.4` 태그를 업로드했습니다. Depth 모델 LFS 객체 1개(99 MB)도 업로드 완료했습니다. 문서·파일 관리 변경은 별도 `chore/repository-cleanup` 브랜치로 관리합니다.
