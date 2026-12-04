# AI Ski Motion Analysis

스마트폰 스키 영상에서 관절 위치와 2차원 각도를 추정하는 연구용 프로토타입이다. 연세대학교 미래캠퍼스 학부연구생 지원 및 교수님 면담에 사용할 수 있도록 모델의 구현 차이를 설명하고, 촬영 조건에 따른 성능을 같은 영상에서 비교할 수 있게 구성했다.

## Windows에서 처음 시작하기

1. [Python 공식 다운로드](https://www.python.org/downloads/windows/)에서 **64비트 Python 3.11 또는 3.12**를 설치한다. 설치 화면에서 **Add Python to PATH**를 선택한다.
2. GitHub 저장소에 로그인한 다음 **Code → Download ZIP**으로 내려받아 압축을 푼다. 또는 Git이 설치되어 있다면 `git clone https://github.com/jw030728/ai-ski-motion-analysis.git`을 실행한다.
3. 압축을 푼 프로젝트 폴더에서 `setup.bat`을 더블 클릭한다. 인터넷 연결이 필요하며 설치, 모델 다운로드, 테스트가 끝날 때까지 기다린다.
4. `run.bat`을 더블 클릭한다. 브라우저가 열리면 잠시 기다린 뒤 [http://localhost:8501](http://localhost:8501)에 접속한다. 자동으로 열리지 않으면 주소를 직접 입력한다.
5. 영상 파일을 업로드하고 모델을 선택한 후 **영상 분석**을 누른다. 각도와 누락 구간을 확인하고 CSV 저장 버튼을 누른다.
6. 종료할 때는 실행 중인 검은 창에서 **Ctrl+C**를 누른다. 테스트만 다시 실행하려면 `test.bat`을 사용한다.

설치 중 Python을 찾지 못하면 Python 3.11 또는 3.12의 64비트 버전을 설치하고 PATH 옵션을 확인한다. 패키지나 모델 다운로드가 실패하면 인터넷 연결과 디스크 여유 공간을 확인하고 `setup.bat`을 다시 실행한다. 가상환경 오류가 계속되면 프로젝트의 `.venv` 폴더를 삭제하고 재설치한다. 포트 8501이 이미 사용 중이면 해당 프로그램을 종료하고 다시 실행한다. 오류 메시지는 창에 표시되며 아무 키나 누르기 전까지 유지된다.

Windows 배치 파일은 실제 Windows에서 아직 검증하지 않았다.

## 설치와 실행

Python 3.11 또는 3.12를 기준으로 구성했고, Linux x86_64와 Python 3.12에서 검증했다. 최초 설치와 가중치 다운로드에는 인터넷을 사용한다. 추론과 파일 처리는 실행 중인 컴퓨터에서 수행되며 유료 API나 별도 서버 계정이 필요 없다.

```bash
python -m venv .venv
source .venv/bin/activate
# Linux/Windows에서 CPU 전용 PyTorch를 먼저 설치하면 CUDA 패키지를 피할 수 있다.
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements.txt
python -m src.download_models
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1
```

Windows PowerShell의 활성화 명령은 `.venv\Scripts\Activate.ps1`이다. macOS에서는 CPU 인덱스 설치 줄을 건너뛰고 `requirements.txt`로 설치한다. 각 운영체제와 아키텍처에 대응하는 MediaPipe·PyTorch 휠이 필요하다. OpenCV 기본 패키지와 contrib 패키지는 두 상위 라이브러리의 의존성 때문에 같은 버전으로 고정했다. 모델 파일은 `models/`에 둔다. GitHub 배포 전 [Ultralytics 라이선스](https://www.ultralytics.com/license)와 모델의 배포 조건을 확인한다.
검증 환경의 전체 패키지 목록은 [Linux Python 3.12 설치 기록](docs/linux-py312-verified-packages.txt)에 있다.

1. 짧은 단일 스키어 영상, 가급적 H.264 MP4를 업로드한다. 장시간 영상은 CSV와 재생 데이터를 메모리에 보관하므로 짧은 클립으로 나눈다.
2. 모델과 관절 점수 임계값을 선택하고 **영상 분석**을 누른다. 원본과 관절 오버레이는 각각 재생할 수 있다. 오버레이는 무음이다.
3. 좌우 무릎·고관절과 상체 기울기의 시계열을 보고, 선택한 관절의 점수와 누락 구간을 확인한다.
4. 필요하면 **자세 오류 의심 구간 표시**에서 검토 각도, 범위, 최소 연속 프레임 수를 지정한다. 구간은 사용자가 정한 영상 내 각도 범위를 벗어난 지점이다. 그래프의 주황색 음영, 구간표, CSV의 `review_flag`로 확인한다.
5. **분석 CSV 저장**을 누르면 프레임 번호와 시간, 관절 좌표·점수·검출 여부, 각도와 검토 결과를 저장한다.

이 구현은 고정 프레임률(CFR)을 가정해 시간축을 `frame / fps`로 계산한다. 스마트폰 원본이 가변 프레임률(VFR)이거나 브라우저에서 지원하지 않는 경우 고정 프레임률 H.264 MP4로 변환한 뒤, 두 모델과 수동 라벨링에 같은 변환본을 사용한다. FPS는 원본 촬영 조건에 맞추고 변환 명령을 기록한다. 아래는 30 FPS 원본에 대한 예시다.

```bash
ffmpeg -i input.mov -vf fps=30 -c:v libx264 -pix_fmt yuv420p -movflags +faststart -an analysis.mp4
```

## 기술 원리

- MediaPipe Pose Landmarker Lite는 VIDEO 모드에서 시간 순서대로 사람과 랜드마크를 추정하고 영상 추적을 활용한다. 정규화된 좌표에 영상의 폭과 높이를 각각 곱한다. YOLO11n-pose는 프레임별로 사람과 키포인트를 예측하고 사람 검출 점수가 가장 높은 결과를 선택한다. 두 모델의 공통 좌우 어깨·팔꿈치·손목·고관절·무릎·발목, 총 12개를 사용한다. [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker), [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- 무릎은 고관절–무릎–발목, 고관절은 어깨–고관절–무릎이 이루는 내각이다. 가운데 점에서 뻗는 두 벡터의 내적을 길이의 곱으로 나누고 역코사인을 취해 0~180°를 구한다. 다리가 펴진 투영에서는 무릎 내각이 180°에 가깝다. 상체는 두 고관절 중점에서 두 어깨 중점으로 향하는 벡터와 영상의 위쪽 방향 사이의 각이다.
- MediaPipe 점수는 `visibility`, YOLO 점수는 키포인트 confidence다. 두 값은 보정된 공통 확률 척도가 아니다. 좌표가 화면 밖에 있거나 점수가 기준 미만이면 좌표와 관련 각도를 비운다. 점수가 반환됐다면 해당 값은 CSV에 남긴다. Matplotlib 그래프는 결측점에서 선을 끊는다.
- OpenCV가 영상 프레임을 읽고 NumPy가 각도를 계산한다. Pandas는 프레임별 기록과 실험 집계를 구성한다. 오버레이는 원본 픽셀 프레임에 공통 관절을 표시하고 H.264로 인코딩한다.

## 실험 방법과 결과

동일 프레임을 두 모델에 전달하는 [비교 실험 절차](experiments/README.md)를 따른다. 영상 SHA-256, 가중치 해시, 조건, 패키지 버전을 실행마다 기록한다. 평가에는 관절 검출률, 수동 라벨 대비 오차, 프레임 안정성 대리지표와 CPU 처리 속도를 사용한다.

Linux Python 3.12에서 테스트 7개가 통과했다. 두 실제 가중치로 스키와 무관한 10프레임 점검 클립에서 모델 추론, 각도, 오버레이와 비교 CSV 생성을 확인했다. 스키 조건별 성능 측정과 수동 라벨 기반 정확도 평가에는 사용 허가를 받은 클립과 수동 라벨이 필요하다. [검증 범위와 실험 상태](results/README.md)

## 기술적 한계와 다음 연구

영상 평면의 2차원 각도로 실제 스키 자세의 적절성을 확정할 수 없다. 카메라 시점, 롤, 원근, 눈과 복장의 대비, 장비로 인한 가림, 모션 블러, 좌우 오인식이 결과를 바꿀 수 있다. 여러 사람이 들어오면 프레임 사이에 대상이 바뀔 수 있다. 고관절 내각은 관절의 해부학적 굴곡각과 단위가 같아도 정의가 다르며, 상체 기준은 중력축이 아닌 영상의 위쪽 방향이다.

먼저 촬영 조건을 통제해 어느 조건에서 누락과 위치 오차가 늘어나는지 확인한다. 후속 연구에서는 스키어 추적, 몸 크기 기준 오차 정규화, 스키 도메인 적응, 카메라 보정과 다중 시점 또는 IMU 기준 검증을 고려한다.

[개발 계획](docs/plan.md) · [선행연구 및 공식 문서](docs/references.md) · [교수님 면담 준비](docs/interview.md) · [데이터 관리](data/README.md)
