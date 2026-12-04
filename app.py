"""로컬 Streamlit 연구 인터페이스."""
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.geometry import ANGLE_NAMES, JOINTS, intervals
from src.models import build_model
from src.video import analyze, suspicion_flags

MODELS = {"MediaPipe Pose Landmarker Lite": "mediapipe", "YOLO11n-pose": "yolo"}
ANGLES = dict(zip(ANGLE_NAMES, ("왼쪽 무릎", "오른쪽 무릎", "왼쪽 고관절", "오른쪽 고관절", "상체 기울기")))


def segment_table(table, mask):
    return pd.DataFrame([
        {"시작 프레임": start, "끝 프레임": end,
         "시작 시각 (초)": table.time_s.iloc[start], "끝 시각 (초)": table.time_s.iloc[end]}
        for start, end in intervals(mask)
    ])


def show_segments(table, mask, empty):
    segments = segment_table(table, mask)
    if segments.empty:
        st.write(empty)
    else:
        st.dataframe(segments, hide_index=True)


def show_plot(table, chosen, joint, flags):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
    for name in chosen:
        axes[0].plot(table.time_s, table[f"{name}_deg"], label=name)
    if chosen:
        axes[0].legend()
    axes[0].set_ylabel("Angle (deg)")
    axes[0].set_ylim(0, 180)
    step = table.time_s.iloc[1] - table.time_s.iloc[0] if len(table) > 1 else 0
    for start, end in intervals(flags):
        axes[0].axvspan(table.time_s.iloc[start], table.time_s.iloc[end] + step,
                        color="orange", alpha=0.25)
    axes[1].plot(table.time_s, table[f"{joint}_score"], color="tab:green")
    for start, end in intervals(~table[f"{joint}_detected"]):
        axes[1].axvspan(table.time_s.iloc[start], table.time_s.iloc[end] + step,
                        color="gray", alpha=0.2)
    axes[1].set(xlabel="Time (s)", ylabel="Model score", ylim=(0, 1.03))
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.set_page_config(page_title="스키 영상 동작 분석", layout="wide")
    st.title("스키 영상 동작 분석")
    st.caption("한 사람이 주로 보이는 고정 프레임률 영상의 2차원 투영을 분석합니다.")
    clip = st.file_uploader("영상 업로드", type=["mp4", "mov", "avi", "mkv"])
    display_model = st.selectbox("자세 추정 모델", list(MODELS))
    minimum_score = 0.5 if MODELS[display_model] == "yolo" else 0.0
    threshold = st.slider("관절 점수 임계값", minimum_score, 1.0, 0.5, 0.05)
    if clip is None:
        st.session_state.pop("analysis", None)
        return
    settings = (clip.file_id, display_model, threshold)
    if st.button("영상 분석", type="primary"):
        st.session_state.pop("analysis", None)
        status = st.empty()
        try:
            with TemporaryDirectory() as directory:
                path = Path(directory) / ("input" + Path(clip.name).suffix.lower())
                path.write_bytes(clip.getbuffer())
                overlay = Path(directory) / "overlay.mp4"
                name = MODELS[display_model]
                model = build_model(name)
                try:
                    def progress(count):
                        if count == 1 or count % 30 == 0:
                            status.text(f"{count}개 프레임 처리 중")

                    table = analyze(path, {name: model}, threshold, overlay, progress)[name]
                finally:
                    model.close()
                st.session_state.analysis = (settings, table, overlay.read_bytes())
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"분석 실패 · {error}")
        finally:
            status.empty()

    result = st.session_state.get("analysis")
    if result is None or result[0] != settings:
        st.video(clip)
        st.caption("원본이 재생되지 않으면 H.264 MP4로 변환한 뒤 다시 올려 주세요.")
        return
    _, table, overlay_bytes = result
    left, right = st.columns(2)
    with left:
        st.subheader("원본")
        st.video(clip)
    with right:
        st.subheader("관절 오버레이")
        st.video(overlay_bytes, format="video/mp4")
    st.caption(f"{len(table)}개 프레임 · 아래 회색 음영은 선택한 관절의 누락 구간입니다.")
    chosen = st.multiselect("표시할 각도", ANGLE_NAMES, default=list(ANGLE_NAMES[:2]), format_func=ANGLES.get)
    joint = st.selectbox("신뢰도 및 누락을 볼 관절", JOINTS, index=8)
    flag_field = pd.Series(False, index=table.index)
    flag_config = {}
    if st.checkbox("자세 오류 의심 구간 표시"):
        target = st.selectbox("검토할 각도", ANGLE_NAMES, format_func=ANGLES.get)
        lower, upper = st.slider("연구자가 지정하는 검토 범위 (°)", 0, 180, (0, 180))
        count = st.number_input("최소 연속 프레임 수", min_value=1, value=3)
        flag_field = suspicion_flags(table, target, lower, upper, count)
        flag_config = {"review_angle": target, "review_lower_deg": lower,
                       "review_upper_deg": upper, "review_min_frames": count}
        st.caption("주황색은 지정 범위를 벗어난 프레임입니다. 실제 스키 자세의 적절성은 2차원 각도만으로 확정할 수 없습니다.")
        show_segments(table, flag_field, "설정한 기준을 벗어난 연속 구간이 없습니다.")
    show_plot(table, chosen, joint, flag_field)
    st.subheader("누락 구간")
    show_segments(table, ~table[f"{joint}_detected"], "선택한 관절의 누락 구간이 없습니다.")
    report = table.assign(model=MODELS[display_model], score_threshold=threshold,
                          review_flag=flag_field, **flag_config)
    st.download_button("분석 CSV 저장", report.to_csv(index=False).encode("utf-8-sig"),
                       "ski_analysis.csv", "text/csv", on_click="ignore")


if __name__ == "__main__":
    main()
