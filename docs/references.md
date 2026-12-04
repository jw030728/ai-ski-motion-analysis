# 선행연구와 공식 기술 문서

## 선행연구

- Bazarevsky et al. (2020), *BlazePose: On-device Real-time Body Pose tracking*. 검출과 추적을 통한 33개 인체 키포인트 추정의 배경을 설명한다. 이 프로토타입은 MediaPipe의 배포용 Pose Landmarker Lite를 사용한다. [논문](https://arxiv.org/abs/2006.10204)
- Bachmann et al.의 Ski 2DPose 연구 데이터는 다양한 촬영 조건의 스키 관절과 스키·폴을 라벨링하고 가시성 정보를 기록한다. 이 프로젝트의 관절 가시성 기록과 관련 있는 주석 사례다. [EPFL 데이터 및 논문 안내](https://www.epfl.ch/labs/cvlab/data/ski-2dpose-dataset/)
- *Deep learning-based 2D keypoint detection in alpine ski racing*. 일반 활주 외에 균형 상실과 낙상 상황에서 여러 2D 포즈 모델을 평가하고 수동 디지타이징에 따른 불확실성을 검토했다. 결과는 해당 연구의 모델과 데이터 조건에 해당한다. [출판사 논문](https://www.sciencedirect.com/science/article/pii/S2772696723000157)
- *A graph-based approach can improve keypoint detection of complex poses*. 알파인 스키 경기의 복잡한 자세에서 관절 구조를 활용하는 접근을 연구했다. 도메인 특화 후속 연구의 사례다. [Scientific Reports](https://doi.org/10.1038/s41598-023-47875-2)

## 공식 문서

- 입력 모드, 타임스탬프 및 키포인트 정의. [MediaPipe Python 가이드](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python)
- YOLO11 변형, 동작과 키포인트 결과 형식. [YOLO11](https://docs.ultralytics.com/models/yolo11/), [Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/), [라이선스](https://www.ultralytics.com/license)
- 비디오 프레임 읽기와 FPS 속성. [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- 로컬 업로드, 재생, CSV 다운로드 위젯. [Streamlit 업로드](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader), [영상](https://docs.streamlit.io/develop/api-reference/media/st.video), [다운로드](https://docs.streamlit.io/develop/api-reference/widgets/st.download_button)
