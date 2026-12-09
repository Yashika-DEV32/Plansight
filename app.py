from pathlib import Path
import hashlib
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from roomdetect import RoomDetector


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="PlanSight | Floorplan Analyzer",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent


# ============================================================
# CUSTOM STYLING
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.7rem;
        padding-bottom: 2.5rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, .18);
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 4px;
    }

    .brand-icon {
        width: 42px;
        height: 42px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 13px;
        background: linear-gradient(135deg, #2563eb, #0f172a);
        color: white;
        font-size: 23px;
    }

    .brand-name {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -.5px;
        color: var(--text-color);
    }

    .hero {
        padding: 30px 32px;
        border-radius: 20px;
        background: linear-gradient(115deg, #101f46 0%, #1d4ed8 100%);
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 12px 35px rgba(29, 78, 216, .16);
    }

    .hero-kicker {
        color: #bfdbfe;
        font-size: .78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }

    .hero h1 {
        color: white;
        font-size: clamp(1.8rem, 3vw, 2.55rem);
        line-height: 1.15;
        margin: 0 0 10px 0;
        font-weight: 800;
    }

    .hero p {
        color: #dbeafe;
        font-size: 1rem;
        max-width: 760px;
        margin: 0;
    }

    .section-heading {
        font-size: 1.12rem;
        font-weight: 750;
        margin: 0 0 5px 0;
    }

    .section-subtitle {
        color: var(--text-color);
        opacity: .65;
        font-size: .88rem;
        margin-bottom: 15px;
    }

    .soft-card {
        border: 1px solid rgba(128, 128, 128, .22);
        border-radius: 16px;
        padding: 17px;
        background: var(--secondary-background-color);
    }

    .step-number {
        display: inline-flex;
        width: 27px;
        height: 27px;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        background: #dbeafe;
        color: #1d4ed8;
        font-size: .82rem;
        font-weight: 800;
        margin-right: 8px;
    }

    .hint {
        font-size: .82rem;
        opacity: .68;
    }

    .result-label {
        font-size: .78rem;
        text-transform: uppercase;
        letter-spacing: .8px;
        opacity: .65;
        font-weight: 700;
    }

    .result-value {
        font-size: 1.65rem;
        font-weight: 800;
        margin-top: 3px;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: .8rem;
        padding-top: 18px;
    }

    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, .18);
        padding: 15px 17px;
        border-radius: 14px;
    }

    div[data-testid="stFileUploader"] {
        border-radius: 14px;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
        min-height: 2.7rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================
def bgr_to_rgb(image):
    """Convert an OpenCV BGR image to RGB for Streamlit."""
    if image is None:
        return None
    image = np.asarray(image)
    if image.ndim == 2:
        return image
    if image.shape[-1] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_uploaded_image(uploaded_file):
    """Read uploaded image safely with PIL."""
    uploaded_file.seek(0)
    return Image.open(uploaded_file).convert("RGB")


def get_file_signature(uploaded_file):
    """Identify an uploaded file so old results are not shown for a new image."""
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


@st.cache_resource(show_spinner="Loading your trained room-detection model...")
def load_detector(model_path, confidence):
    return RoomDetector(
        model_path=model_path,
        confidence_threshold=confidence,
        min_area_frac=0.001,
        max_area_frac=0.40,
    )


def clear_previous_results():
    for key in (
        "floorplan_results",
        "floorplan_detector",
        "floorplan_filename",
        "floorplan_signature",
        "floorplan_confidence",
    ):
        st.session_state.pop(key, None)


def make_overlay(detector, results, show_filled, show_boundaries):
    return detector.highlight_rooms(
        results,
        show_boundaries=show_boundaries,
        show_filled=show_filled,
    )


def make_boundary_image(detector, results):
    return detector.extract_boundaries_only(results)


def build_room_dataframe(scores):
    return pd.DataFrame(
        {
            "Room": [f"Room {index + 1}" for index in range(len(scores))],
            "Confidence": [float(score) for score in scores],
            "Confidence (%)": [f"{float(score):.1%}" for score in scores],
        }
    )


# ============================================================
# SESSION STATE
# ============================================================
if "floorplan_results" not in st.session_state:
    st.session_state.floorplan_results = None


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">⌂</div>
            <div class="brand-name">PlanSight</div>
        </div>
        <div class="hint">AI floorplan intelligence</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### Detection settings")

    default_model = ROOT / "model_final.pth"
    model_path = st.text_input(
        "Model checkpoint",
        value=str(default_model) if default_model.exists() else "model_final.pth",
        help="Select the trained .pth checkpoint from your project.",
    )

    confidence = st.slider(
        "Confidence level",
        min_value=0.10,
        max_value=0.95,
        value=0.70,
        step=0.05,
        help=(
            "Higher confidence is stricter and may return fewer rooms. "
            "Lower confidence may find more rooms but can include false detections."
        ),
    )

    st.caption("Display options")
    show_filled = st.toggle("Fill detected room areas", value=True)
    show_boundaries = st.toggle("Show room outlines", value=True)

    st.divider()
    with st.expander("About the AI model", expanded=False):
        st.write("**Architecture:** Mask R-CNN")
        st.write("**Backbone:** ResNet-50 + FPN")
        st.write("**Detects:** Room regions")
        st.write("**Processing:** CUDA GPU when available, otherwise CPU")
        st.caption(
            "The model detects room regions. It does not identify semantic room "
            "types such as kitchen, bedroom or bathroom."
        )

    st.divider()
    st.caption("Tip: Use a clear, top-down floorplan image for better results.")


# ============================================================
# HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Smart space analysis</div>
        <h1>Understand your floorplan in seconds.</h1>
        <p>
            Upload an architectural floorplan and let PlanSight identify room
            regions, visualize segmentation boundaries and prepare downloadable
            analysis results.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MAIN WORKSPACE
# ============================================================
upload_col, guide_col = st.columns([1.55, 1], gap="large")

with upload_col:
    st.markdown(
        '<div class="section-heading"> <span class="step-number">1</span> Upload your floorplan</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Choose an image from your device to begin the analysis.</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose a floorplan image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        label_visibility="collapsed",
        help="Supported formats: PNG, JPG, JPEG and TIFF.",
    )

with guide_col:
    st.markdown(
        '<div class="section-heading">How it works</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="soft-card">
            <p><b>① Upload</b><br><span class="hint">Select a clear floorplan image.</span></p>
            <p><b>② Analyse</b><br><span class="hint">The trained AI model detects room regions.</span></p>
            <p><b>③ Explore</b><br><span class="hint">Review the highlighted rooms and confidence scores.</span></p>
            <p style="margin-bottom:0"><b>④ Export</b><br><span class="hint">Download images and a room summary.</span></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if uploaded_file is not None:
    current_signature = get_file_signature(uploaded_file)

    if st.session_state.get("floorplan_signature") != current_signature:
        clear_previous_results()

    st.markdown("---")
    preview_col, action_col = st.columns([1.5, 1], gap="large")

    with preview_col:
        st.markdown("#### Image preview")
        try:
            preview_image = load_uploaded_image(uploaded_file)
            st.image(
                preview_image,
                caption=f"{uploaded_file.name}  •  {preview_image.width} × {preview_image.height} px",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
            preview_image = None

    with action_col:
        st.markdown("#### Ready to analyse?")
        st.write(
            "Your floorplan will be processed using the trained Mask R-CNN model. "
            "The original image is not modified."
        )
        st.info(
            f"Selected confidence: **{confidence:.0%}**\n\n"
            f"Image size: **{preview_image.width:,} × {preview_image.height:,} px**"
            if preview_image is not None
            else "Please upload a valid floorplan image."
        )

        detect_clicked = st.button(
            "✨ Analyse floorplan",
            type="primary",
            use_container_width=True,
            disabled=preview_image is None,
        )

        if st.button(
            "Clear current image",
            use_container_width=True,
            disabled=preview_image is None,
        ):
            clear_previous_results()
            st.rerun()

    if detect_clicked:
        model_file = Path(model_path).expanduser()

        if not model_file.is_file():
            st.error(
                f"Model checkpoint not found:\n\n`{model_file}`\n\n"
                "Check the model path in the sidebar and try again."
            )
        else:
            temp_path = None
            try:
                uploaded_file.seek(0)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp:
                    temp.write(uploaded_file.getvalue())
                    temp_path = temp.name

                with st.spinner("PlanSight is analysing your floorplan..."):
                    detector = load_detector(str(model_file), confidence)
                    results = detector.detect_rooms(temp_path)

                st.session_state["floorplan_results"] = results
                st.session_state["floorplan_detector"] = detector
                st.session_state["floorplan_filename"] = uploaded_file.name
                st.session_state["floorplan_signature"] = current_signature
                st.session_state["floorplan_confidence"] = confidence
                st.success("Analysis completed successfully!")
            except Exception as exc:
                st.error("Something went wrong while analysing the floorplan.")
                with st.expander("View technical error details"):
                    st.exception(exc)
            finally:
                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink(missing_ok=True)

# ============================================================
# RESULTS
# ============================================================
results = st.session_state.get("floorplan_results")
detector = st.session_state.get("floorplan_detector")

if results is not None and detector is not None:
    st.markdown("---")
    st.markdown(
        '<div class="section-heading"><span class="step-number">2</span> Your analysis results</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Review the detected room regions and export your results.</div>',
        unsafe_allow_html=True,
    )

    count = int(results.get("num_rooms", 0))
    scores = np.asarray(results.get("scores", []), dtype=float)

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Rooms detected", count)
    metric2.metric(
        "Average confidence",
        f"{scores.mean():.1%}" if len(scores) else "—",
    )
    metric3.metric(
        "Detection threshold",
        f"{st.session_state.get('floorplan_confidence', confidence):.0%}",
    )

    if count == 0:
        st.warning(
            "No rooms were detected with the current settings. "
            "Try lowering the confidence level or uploading a clearer floorplan."
        )
    else:
        original_rgb = bgr_to_rgb(results["image"])
        overlay_rgb = bgr_to_rgb(
            make_overlay(detector, results, show_filled, show_boundaries)
        )
        boundary_image = make_boundary_image(detector, results)

        # Boundary output may be a single-channel image or a BGR image.
        if boundary_image is not None and boundary_image.ndim == 3:
            boundary_display = bgr_to_rgb(boundary_image)
        else:
            boundary_display = boundary_image

        image_tab, rooms_tab, export_tab = st.tabs(
            ["🖼️ Visual results", "📋 Room details", "⬇️ Export"]
        )

        with image_tab:
            view_choice = st.radio(
                "Choose a view",
                ["Detected rooms", "Original floorplan", "Room boundaries"],
                horizontal=True,
                label_visibility="collapsed",
            )

            if view_choice == "Detected rooms":
                st.image(
                    overlay_rgb,
                    caption="Floorplan with detected room regions",
                    use_container_width=True,
                )
            elif view_choice == "Original floorplan":
                st.image(
                    original_rgb,
                    caption="Original uploaded floorplan",
                    use_container_width=True,
                )
            else:
                st.image(
                    boundary_display,
                    caption="Extracted room boundaries",
                    use_container_width=True,
                )

        room_df = build_room_dataframe(scores)

        with rooms_tab:
            st.markdown("#### Individual room detections")
            st.caption(
                "Confidence represents the model's confidence score for each detected region."
            )
            display_df = room_df[["Room", "Confidence (%)"]].copy()
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Confidence distribution")
            chart_df = pd.DataFrame(
                {
                    "Room": room_df["Room"],
                    "Confidence": room_df["Confidence"],
                }
            ).set_index("Room")
            st.bar_chart(chart_df, y="Confidence")

        with export_tab:
            st.markdown("#### Download your analysis")
            st.write(
                "Save the visual outputs and room confidence summary for "
                "documentation or further analysis."
            )

            overlay_ok, overlay_buffer = cv2.imencode(
                ".png",
                cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
                if overlay_rgb.ndim == 3
                else overlay_rgb,
            )

            boundary_to_save = (
                cv2.cvtColor(boundary_display, cv2.COLOR_RGB2BGR)
                if boundary_display is not None and boundary_display.ndim == 3
                else boundary_display
            )
            boundary_ok, boundary_buffer = (
                cv2.imencode(".png", boundary_to_save)
                if boundary_to_save is not None
                else (False, None)
            )

            export1, export2 = st.columns(2)
            with export1:
                if overlay_ok:
                    st.download_button(
                        "⬇️ Download highlighted floorplan",
                        data=overlay_buffer.tobytes(),
                        file_name="plansight_detected_rooms.png",
                        mime="image/png",
                        use_container_width=True,
                    )
            with export2:
                if boundary_ok:
                    st.download_button(
                        "⬇️ Download room boundaries",
                        data=boundary_buffer.tobytes(),
                        file_name="plansight_room_boundaries.png",
                        mime="image/png",
                        use_container_width=True,
                    )

            csv_data = room_df[["Room", "Confidence", "Confidence (%)"]].to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download room summary (CSV)",
                data=csv_data,
                file_name="plansight_room_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )

# ============================================================
# EMPTY STATE / MODEL INFORMATION
# ============================================================
elif uploaded_file is None:
    st.markdown("---")
    st.markdown("### Your workspace is ready")
    empty1, empty2, empty3 = st.columns(3)
    with empty1:
        st.markdown("#### 🧠 AI-powered detection")
        st.caption("Uses your trained Mask R-CNN model to identify room regions.")
    with empty2:
        st.markdown("#### 🎯 Visual segmentation")
        st.caption("Explore detected regions, filled masks and room boundaries.")
    with empty3:
        st.markdown("#### 📁 Easy export")
        st.caption("Download the processed images and room confidence summary.")

with st.expander("About PlanSight and its results"):
    st.markdown(
        """
        **PlanSight** uses the existing project inference code and trained model weights.

        1. **Input:** An uploaded floorplan image.
        2. **Preprocessing:** The image is passed to the existing inference pipeline.
        3. **Detection:** Mask R-CNN predicts room bounding boxes, segmentation masks and confidence scores.
        4. **Filtering:** The inference implementation applies its confidence and room-area filters.
        5. **Output:** The app displays detected regions, boundaries and per-room confidence scores.

        **Model:** Mask R-CNN with a ResNet-50-FPN backbone.

        **Important limitations:** The model detects room regions. It does not currently identify
        semantic room types such as bedroom, kitchen or bathroom, and its confidence score is
        not a guarantee that a detection is correct. This frontend runs inference only; it does
        not retrain or independently validate the model.
        """
    )

st.markdown(
    """
    <div class="footer">
        PlanSight · Floorplan room segmentation · Powered by your trained PyTorch model
    </div>
    """,
    unsafe_allow_html=True,
)
