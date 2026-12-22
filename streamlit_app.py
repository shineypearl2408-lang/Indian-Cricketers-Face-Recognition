import streamlit as st
import cv2
import numpy as np

from utils import face_engine, prediction

# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Cricket Vision | Player Identification",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Visual theme
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #172033;
        --muted: #68738a;
        --blue: #2457e6;
        --blue-dark: #173fb7;
        --surface: #ffffff;
        --line: #e7ebf3;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 85% 2%, rgba(36,87,230,.09), transparent 24rem),
          linear-gradient(180deg, #f7f9fd 0%, #f3f6fb 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: #101a31;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #e9efff; }
    [data-testid="stSidebar"] .stCaption { color: #aebbd7 !important; }
    .brand {
        display:flex; align-items:center; gap:12px; margin: 5px 0 30px;
    }
    .brand-mark {
        width:44px;height:44px;border-radius:14px;display:grid;place-items:center;
        background:linear-gradient(135deg,#4778ff,#2149c7);font-size:23px;
        box-shadow:0 8px 22px rgba(36,87,230,.35);
    }
    .brand-name {font:700 17px 'Space Grotesk',sans-serif;letter-spacing:.2px;color:white;}
    .brand-sub {font-size:11px;color:#9eadd0;margin-top:2px;letter-spacing:1.4px;text-transform:uppercase;}
    .side-label {font-size:10px;letter-spacing:1.6px;text-transform:uppercase;color:#8292b5;margin:22px 0 8px;}
    .side-note {
        background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.1);
        padding:13px;border-radius:13px;font-size:12px;line-height:1.6;color:#c5d0e8;
    }
    .hero {
        padding: 27px 30px 25px; border-radius: 22px; color:white;
        background:linear-gradient(120deg,#12254c 0%,#1e48a6 60%,#2865ed 100%);
        box-shadow:0 16px 38px rgba(26,62,142,.16); margin: 4px 0 23px;
        position:relative; overflow:hidden;
    }
    .hero:after {
        content:'🏏'; position:absolute; right:35px; top:5px; font-size:100px;
        opacity:.12; transform:rotate(-18deg);
    }
    .eyebrow {font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#b9ccff;font-weight:700;}
    .hero h1 {font:700 clamp(27px,3vw,38px) 'Space Grotesk',sans-serif;margin:8px 0 8px;color:white;}
    .hero p {margin:0;color:#dce6ff;font-size:14px;max-width:650px;line-height:1.65;}
    .section-title {font:700 19px 'Space Grotesk',sans-serif;color:#18233a;margin:2px 0 5px;}
    .section-sub {font-size:13px;color:#758098;margin-bottom:15px;}
    .panel {
        background:rgba(255,255,255,.92); border:1px solid var(--line);
        border-radius:18px; padding:20px 21px; box-shadow:0 7px 22px rgba(30,50,90,.045);
    }
    .metric {
        background:white;border:1px solid var(--line);border-radius:15px;padding:15px 17px;
        box-shadow:0 5px 16px rgba(30,50,90,.035);height:100%;
    }
    .metric-label {font-size:11px;text-transform:uppercase;letter-spacing:1.1px;color:#7b8498;font-weight:700;}
    .metric-value {font:700 23px 'Space Grotesk',sans-serif;color:#1a2a4b;margin-top:5px;}
    .metric-hint {font-size:11px;color:#8992a5;margin-top:2px;}
    .result-card {
        background:white;border:1px solid var(--line);border-radius:15px;padding:16px 17px;
        margin:9px 0;box-shadow:0 5px 16px rgba(30,50,90,.035);
    }
    .known-pill {display:inline-block;background:#e8f7ef;color:#137a45;padding:4px 9px;border-radius:20px;font-size:11px;font-weight:700;}
    .unknown-pill {display:inline-block;background:#fff2e5;color:#a95b0a;padding:4px 9px;border-radius:20px;font-size:11px;font-weight:700;}
    .footer {text-align:center;color:#929bad;font-size:11px;padding:25px 0 8px;}
    div.stButton > button[kind="primary"] {
        background:linear-gradient(110deg,#2457e6,#3475ff);border:0;border-radius:11px;
        padding:.68rem 1.2rem;font-weight:700;box-shadow:0 7px 16px rgba(36,87,230,.2);
    }
    div.stButton > button {border-radius:10px;}
    [data-testid="stFileUploader"] {
        background:#fbfcff;border:1px dashed #b9c8e7;border-radius:14px;padding:12px;
    }
    [data-testid="stImage"] img {border-radius:13px;}
    .stAlert {border-radius:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">🏏</div>
          <div><div class="brand-name">CRICKET VISION</div>
          <div class="brand-sub">Face identification</div></div>
        </div>
        <div class="side-label">Workspace</div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        ["Identify player", "How it works"],
        label_visibility="collapsed",
    )
    st.markdown('<div class="side-label">System status</div>', unsafe_allow_html=True)
    try:
        model_ready = training_ready = face_engine.weights_present()
    except Exception:
        model_ready = False
    try:
        from utils import training
        training_ready = training.model_ready() and model_ready
    except Exception:
        training_ready = False

    if training_ready:
        st.success("Recognition model ready")
    else:
        st.warning("Model files or training data may be missing")
    st.markdown(
        """
        <div class="side-note">
        <b>Privacy first</b><br>
        Images are processed by the local Python application. Use photos you have
        permission to use. Similarity scores are matching scores, not probabilities.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.caption("Powered by OpenCV · YuNet · SFace")

# ---------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Indian cricket · AI-assisted recognition</div>
      <h1>Know the face. Name the player.</h1>
      <p>Upload a cricket photograph to detect faces and compare them with the
      players included in your trained recognition model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "How it works":
    st.markdown('<div class="section-title">How Cricket Vision works</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">The recognition pipeline stays exactly as implemented in your existing model.</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Upload", "Choose a JPG, JPEG, PNG, BMP or WEBP photograph."),
        ("02", "Detect", "The existing YuNet face detector locates faces in the image."),
        ("03", "Compare", "The existing SFace embeddings and trained classifier compare each detected face."),
        ("04", "Review", "View the annotated image, player match and similarity score."),
    ]
    cols = st.columns(4)
    for col, (number, heading, description) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="panel"><div style="font-size:12px;color:#4774ed;font-weight:800">{number}</div>'
                f'<div style="font:700 16px Space Grotesk;margin:10px 0 6px;color:#1b2a49">{heading}</div>'
                f'<div style="font-size:12px;line-height:1.6;color:#758098">{description}</div></div>',
                unsafe_allow_html=True,
            )
    st.info("To add players or retrain the model, use the existing training workflow in your project. This Streamlit interface does not change model architecture, weights, thresholds or prediction logic.")
else:
    # Top metrics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric"><div class="metric-label">Task</div><div class="metric-value">Face ID</div><div class="metric-hint">Cricket player matching</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric"><div class="metric-label">Input formats</div><div class="metric-value">5 types</div><div class="metric-hint">JPG · PNG · BMP · WEBP</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric"><div class="metric-label">Processing</div><div class="metric-value">On-device</div><div class="metric-hint">Runs through your Python app</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown('<div class="section-title">Upload photograph</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">For best results, use a sharp, well-lit image with clearly visible faces.</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Drop your image here or browse files",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported formats: JPG, JPEG, PNG, BMP and WEBP.",
        )
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            img = face_engine.load_image(file_bytes)
            if img is None:
                st.error("Unable to read this image. Please try another file.")
            else:
                original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                st.image(original_rgb, caption=uploaded_file.name, use_container_width=True)
                identify = st.button("✨  Identify cricket player", type="primary", use_container_width=True)
                if identify:
                    if not training_ready:
                        st.error("The model is not ready. Check that the pretrained weights are present and that the model has been trained.")
                    else:
                        with st.spinner("Detecting faces and matching players..."):
                            try:
                                result = prediction.predict_image(img)
                                st.session_state["cricket_result"] = result
                                st.session_state["cricket_image"] = img.copy()
                            except Exception as error:
                                st.error("Something went wrong while processing the image.")
                                st.exception(error)

    with right:
        st.markdown('<div class="section-title">Identification results</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Your results will appear here after analysis.</div>', unsafe_allow_html=True)
        if "cricket_result" not in st.session_state:
            st.markdown(
                """
                <div class="panel" style="text-align:center;padding:48px 20px">
                  <div style="font-size:38px">🔎</div>
                  <div style="font:700 16px Space Grotesk;color:#263653;margin:12px 0 5px">Waiting for an image</div>
                  <div style="font-size:12px;color:#8992a5">Upload a photograph and select Identify to see detected players.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            result = st.session_state["cricket_result"]
            img = st.session_state["cricket_image"]
            faces = result.get("faces", [])

            if result.get("status") == "no_face" or not faces:
                st.warning(result.get("message", "No faces were detected in this photograph."))
            else:
                annotated = img.copy()
                height, width = annotated.shape[:2]
                for face in faces:
                    x, y, w, h = face["box"]
                    x1, y1 = int(x * width), int(y * height)
                    x2, y2 = int((x + w) * width), int((y + h) * height)
                    color = (35, 175, 105) if face["known"] else (30, 145, 235)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(2, width // 500))
                    cv2.putText(
                        annotated, str(face["name"]), (x1, max(y1 - 10, 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(.55, width / 1800),
                        color, 2, cv2.LINE_AA,
                    )
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected faces and predicted labels", use_container_width=True)

                known_count = sum(1 for face in faces if face.get("known"))
                unknown_count = len(faces) - known_count
                a, b = st.columns(2)
                a.metric("Recognized", known_count)
                b.metric("Unknown", unknown_count)

                for index, face in enumerate(faces, start=1):
                    is_known = bool(face.get("known"))
                    pill = '<span class="known-pill">MATCH FOUND</span>' if is_known else '<span class="unknown-pill">UNKNOWN PERSON</span>'
                    st.markdown(
                        f'<div class="result-card"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px">'
                        f'<b style="color:#1c2b48">Face {index}</b>{pill}</div>'
                        f'<div style="font:700 19px Space Grotesk;color:#1d3158;margin:9px 0 3px">{face.get("name","Unknown Person")}</div>'
                        f'<div style="font-size:12px;color:#778198">Similarity score: <b>{float(face.get("similarity",0)):.3f}</b></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if not is_known and face.get("closest"):
                        st.caption(f"Closest trained player: {face['closest']}")

                st.caption("Similarity is a model matching score, not a calibrated probability of correctness.")
                if result.get("message"):
                    st.info(result["message"])

                if st.button("Clear result", use_container_width=False):
                    st.session_state.pop("cricket_result", None)
                    st.session_state.pop("cricket_image", None)
                    st.rerun()

st.markdown(
    '<div class="footer">CRICKET VISION &nbsp;·&nbsp; Indian Cricket Face Identification &nbsp;·&nbsp; OpenCV + Machine Learning</div>',
    unsafe_allow_html=True,
)
