<div align="center">
 
# 🚁 Firedrone · SI Frontier
 
### 🔥 GPS 없는 실내에서 생존자를 찾아 출구로 안내하는 자율 구조 드론
 
<br/>
 
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics_YOLO-111F68?style=flat-square&logo=yolo&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![RoboMaster TT](https://img.shields.io/badge/RoboMaster_TT-000000?style=flat-square&logo=dji&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
 
</div>
 
<br/>
 
## 📌 Overview
 
화재나 붕괴 현장처럼 사람이 들어가기 위험한 실내에서는 GPS를 쓸 수 없고 시야도 제한됩니다.
**Firedrone**은 소형 드론 **RoboMaster TT** 한 대가 **카메라 영상**과 **전방 ToF 거리 센서**만으로 생존자를 찾아 안내하도록 만든 프로젝트입니다.
 
<table>
  <tr>
    <th width="33%">🔍 탐색</th>
    <th width="33%">🧭 안내</th>
    <th width="33%">🛬 복귀</th>
  </tr>
  <tr>
    <td>복도에서 열린 문을 찾아 교실로 진입하고, 교실을 돌며 사람을 탐지합니다.</td>
    <td>영상과 ToF를 함께 확인하며 사람에게 다가가 LED에 <code>EXIT</code>를 표시합니다.</td>
    <td>기록한 경로로 돌아와 출구를 다시 정렬한 뒤 이륙 지점에 착륙합니다.</td>
  </tr>
</table>
 
<br/>
 
## 🗺️ Mission Flow

<p align="center">
  <img width="1200" height="430" alt="mission_flow" src="https://github.com/user-attachments/assets/4f7a0c0e-5d88-42a7-b43d-cc54651d1aa7" />
</p>
 
| Stage | 모듈 | 동작 |
|---|---|---|
| **1. 복도** | `corridor_runtime.py` | 목표 높이로 이륙해 오른쪽의 열린 문을 찾고, 문 중앙을 맞춘 뒤 교실로 진입합니다. 복도에서 사람을 먼저 찾으면 바로 접근 단계로 넘어갑니다. |
| **2. 교실** | `classroom_fusion_runtime.py` | 교실을 돌며 사람을 찾고 영상·ToF로 접근해 `EXIT`를 표시합니다. 보이지 않으면 설정한 횟수만큼 다시 탐색합니다. |
| **3. 복귀** | `exit_guidance.py` `fusion_route.py` | 기록한 경로로 돌아와 출구를 재확인하고 이륙 지점에 착륙합니다. 출구를 확인하지 못하면 추정 위치만으로 문을 통과하지 않습니다. |
 
전체 임무는 `rescue_mission.py` 하나가 **한 번의 연결, 하나의 모델**로 이어서 실행합니다.
 
<br/>
 
## ✨ Features
 
| 기능 | 설명 |
|---|---|
| **열린 문 인식** | 사람·문·문틀·창문·거울을 탐지하는 YOLO 장면 모델과 문 열림/닫힘 판별기로 닫힌 문을 후보에서 제외 |
| **문 정렬과 진입** | `strafe` · `aim` · `shift` 세 가지 정렬 방식, 단계적 진입과 개구부 검사 |
| **단안 깊이 추정** | Depth Anything V2 Small로 화면의 가까운 곳과 먼 곳을 구분해 진입 판단 보조 |
| **영상 + ToF 융합 접근** | 영상 탐지와 ToF 거리를 교차 확인하며 접근하고, 둘이 어긋나면 즉시 정지 |
| **EXIT 신호** | 최종 거리에 도달하면 LED 매트릭스에 `EXIT` 표시 |
| **안전 장치** | 단계별 승인, 영상 끊김 자동 복구(최대 3회), 배터리·센서 사전 점검, 언제든 중단·착륙 |
 
<br/>
 
## 🛠️ Tech Stack
 
| 분류 | 사용 기술 |
|---|---|
| 🚁 **Hardware** | DJI RoboMaster TT · 전방 ToF · LED 매트릭스 |
| 🎮 **Control** | Python · djitellopy |
| 🤖 **Vision AI** | Ultralytics YOLO · 문 상태 판별기 · Depth Anything V2 Small (Transformers) |
| ⚙️ **Processing** | PyTorch · OpenCV · NumPy |
| 🧪 **Testing** | pytest · JSONL 비행 로그 · 오프라인 측정 보고서 |
 
<br/>
 
## 🚀 Quick Start
 
#### 1️⃣ 설치
 
```powershell
git clone https://github.com/SWUFly2026/Firedrone-SI_Frontier.git
cd Firedrone-SI_Frontier
pip install -r requirements.txt
```
 
#### 2️⃣ 드론 연결
 
노트북을 RoboMaster TT의 Wi-Fi에 연결합니다. 기본 주소는 `192.168.10.1`입니다.
 
#### 3️⃣ 실행
 
```powershell
# 미리보기 (이륙하지 않고 영상과 탐지 결과만 확인)
python rescue_mission.py --host 192.168.10.1
 
# 비행 (단계마다 수동 승인)
python rescue_mission.py --host 192.168.10.1 --arm --visual-clearance
 
# 자동 승인 (복도·교실 단계 승인을 입력 없이 진행)
python rescue_mission.py --host 192.168.10.1 --arm --visual-clearance --auto-approve
```
 
> [!TIP]
> `--arm`이 없으면 이륙하지 않습니다. 처음에는 미리보기로 탐지가 잘 되는지부터 확인하세요.
 
<details>
<summary><b>⌨️ 조작 키</b></summary>
<br/>
 
| 동작 | 터미널 | 영상 창 |
|---|---|---|
| 승인 | `Enter` | `Enter` |
| 건너뛰기 | `n` + `Enter` | `N` |
| 중단·착륙 | `l` / `q` + `Enter` | `L` / `Q` |
 
승인 요청은 15초 안에 응답하지 않으면 거절됩니다.
 
</details>
 
<details>
<summary><b>⚙️ 주요 옵션</b></summary>
<br/>
 
| 옵션 | 기본값 | 설명 |
|---|:---:|---|
| `--takeoff-height-cm` | `150` | 이륙 후 목표 높이 |
| `--room-entry-cm` | `200` | 문 정렬 후 진입 거리 |
| `--align-mode` | `strafe` | 문 정렬 방식 (`strafe` / `aim` / `shift`) |
| `--search-height-cm` | `0` | 교실 탐색 높이 (0이면 진입 높이 유지) |
| `--final-standoff-cm` | `30` | 사람 앞 최종 ToF 거리 |
| `--min-battery` | `70` | 비행에 필요한 최소 배터리(%) |
| `--no-door-state` | | 문 열림/닫힘 판별 끄기 |
| `--no-corridor-return` | | 복도 복귀 생략 |
 
전체 옵션은 `python rescue_mission.py --help`로 확인할 수 있습니다.
 
</details>
 
<br/>
 
## 📂 Project Structure
 
<details>
<summary><b>📁 파일 구조 펼치기</b></summary>
<br/>
 
```text
Firedrone-SI_Frontier/
│
├── rescue_mission.py            통합 임무 실행 · 단계 전환
├── corridor_runtime.py          Stage 1  복도 탐색 · 문 진입
├── classroom_fusion_runtime.py  Stage 2  교실 탐색 · 접근 · 복귀
├── classroom_person_runtime.py  근거리 사람 · EXIT 신호 실험
├── scene_runtime.py             장면 인식 · 영상 · 센서 공통 런타임
│
├── door_alignment.py            문 정렬
├── door_state.py                문 열림/닫힘 판별
├── aperture_guard.py            개구부 검사
├── exit_guidance.py             출구 탐색
├── depth_sense.py               단안 깊이 추정
│
├── person_fusion.py             영상 + ToF 사람 융합
├── far_approach.py              원거리 접근
├── final_approach.py            최종 접근
├── fusion_control.py            융합 제어
├── fusion_route.py              경로 기록 · 복귀
│
├── sensor_diagnostics.py        센서 측정
├── measurement_report.py        오프라인 측정 보고서
├── camera_capture.py            원본 이미지 수집
│
├── models/                      YOLO 장면 모델 · 문 상태 판별기 · Depth Anything V2
├── flight_logs/                 비행 로그 예시 (JSONL)
├── tests/                       pytest 테스트
├── docs/                        README 이미지
└── OPERATIONS.md                측정 · 보정 · 단독 실행 안내
```
 
`corridor_runtime.py`, `classroom_fusion_runtime.py`, `classroom_person_runtime.py`는 단계별로 따로 실행할 수도 있습니다.
 
</details>
 
<br/>
 
## 🧪 Testing
 
```powershell
python -m pytest tests -q
```
 
문 정렬, 진입, 사람 접근, 복귀, 안전 명령, 영상 복구 등 단계별 로직을 실제 비행 없이 검증합니다.
센서 측정과 보정, 지상 진단, 단독 실행 방법은 **[OPERATIONS.md](OPERATIONS.md)** 에 정리했습니다.
 
<br/>
 
## ⚠️ Safety & Limitations
 
> [!WARNING]
> 연구·교육용 프로토타입입니다. 실제 재난 현장에서의 안전을 보증하지 않습니다.
 
- 진입·복귀 위치는 명령과 텔레메트리로 **추정**한 값이며, 실제 문 통과나 장애물 없는 공간을 보증하지 않습니다.
- 전방 ToF는 측면·상방·유리·낮은 물체를 충분히 감지하지 못합니다. 화면에 아무것도 없어 보여도 통로가 비었다는 뜻은 아닙니다.
- `--auto-approve`를 써도 영상·센서·배터리 검사와 `L`/`Q` 중단은 유지되지만, 천장·측면 경로·문 통과 공간·참가자 상태는 자동으로 확인하지 않습니다. **비행 전에 반드시 현장을 확인하세요.**
- 장면 모델에는 일반 가구 클래스가 없고, 통신이 끊긴 뒤의 제어는 보장할 수 없습니다.
 
<br/>
 
## 👥 Team
 
**SWUFly2026** · 서울여자대학교 🎓
 
<table>
  <tr>
    <td align="center" width="150">
      <a href="https://github.com/sua710"><img src="https://github.com/sua710.png" width="88" alt="강수아"/><br/><b>강수아</b></a><br/><sub>@sua710</sub>
    </td>
    <td align="center" width="150">
      <a href="https://github.com/0nyuk"><img src="https://github.com/0nyuk.png" width="88" alt="김온유"/><br/><b>김온유</b></a><br/><sub>@0nyuk</sub>
    </td>
    <td align="center" width="150">
      <a href="https://github.com/YejiAn108"><img src="https://github.com/YejiAn108.png" width="88" alt="안예지"/><br/><b>안예지</b></a><br/><sub>@YejiAn108</sub>
    </td>
    <td align="center" width="150">
      <a href="https://github.com/yeony3436-aa"><img src="https://github.com/yeony3436-aa.png" width="88" alt="조수연"/><br/><b>조수연</b></a><br/><sub>@yeony3436-aa</sub>
    </td>
  </tr>
</table>
 
<br/>
 
<div align="center">
 
<sub>Made with 🚁 by <b>SWUFly2026</b></sub>
 
</div>
 ![Uploading mission_flow.svg…]()
