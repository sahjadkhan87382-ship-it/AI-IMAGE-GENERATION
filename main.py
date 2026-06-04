import torch
import streamlit as st
from diffusers import StableDiffusionPipeline
from PIL import Image
import time
import io
import base64

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="DreamForge · AI Image Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300&family=DM+Mono:wght@300;400&family=Syne:wght@400;700;800&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #080810 !important;
    color: #e8e4dc !important;
    font-family: 'DM Mono', monospace;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(120, 80, 255, 0.18) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(255, 100, 60, 0.12) 0%, transparent 60%),
        #080810 !important;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: #0e0e1a !important; border-right: 1px solid rgba(255,255,255,0.06); }
.block-container { padding: 2rem 3rem 4rem !important; max-width: 1200px !important; }

/* ── Hide default elements ── */
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 3.5rem 0 2rem;
    position: relative;
}
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.35em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.35);
    margin-bottom: 1rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(3rem, 7vw, 6rem);
    font-weight: 800;
    line-height: 0.95;
    background: linear-gradient(135deg, #fff 0%, rgba(255,255,255,0.55) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.03em;
}
.hero-title span {
    background: linear-gradient(135deg, #a78bfa 0%, #f472b6 50%, #fb923c 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-size: 1.25rem;
    color: rgba(255,255,255,0.4);
    margin-top: 1rem;
    font-weight: 300;
    letter-spacing: 0.02em;
}
.hero-rule {
    width: 60px;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(167,139,250,0.6), transparent);
    margin: 2rem auto 0;
}

/* ── Prompt Box ── */
.prompt-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.3);
    margin-bottom: 0.6rem;
}

[data-testid="stTextArea"] textarea {
    background: #0a0a12 !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    color: #e8e4dc !important;
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 1.15rem !important;
    font-weight: 300 !important;
    padding: 1.1rem 1.4rem !important;
    line-height: 1.7 !important;
    caret-color: #a78bfa;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
    resize: none !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: rgba(167,139,250,0.5) !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.08), 0 8px 32px rgba(0,0,0,0.4) !important;
    outline: none !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: rgba(255,255,255,0.18) !important; }

/* ── Sliders ── */
[data-testid="stSlider"] > div > div > div > div {
    background: rgba(167,139,250,0.8) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: #a78bfa !important;
    box-shadow: 0 0 12px rgba(167,139,250,0.6) !important;
}
.stSlider label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    color: rgba(255,255,255,0.4) !important;
}

/* ── Generate Button ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #7c3aed 0%, #a855f7 50%, #ec4899 100%) !important;
    color: #fff !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.9rem 2rem !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 24px rgba(124,58,237,0.35) !important;
    position: relative !important;
    overflow: hidden !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 36px rgba(124,58,237,0.55) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Config Card ── */
.config-card {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(10px);
}
.config-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.35em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.28);
    margin-bottom: 1.2rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}

/* ── Output Canvas ── */
.canvas-wrap {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 1.6rem;
    min-height: 520px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    position: relative;
    overflow: hidden;
}
.canvas-wrap::before {
    content: '';
    position: absolute;
    inset: 0;
    background:
        radial-gradient(circle at 30% 30%, rgba(167,139,250,0.04) 0%, transparent 50%),
        radial-gradient(circle at 70% 70%, rgba(244,114,182,0.04) 0%, transparent 50%);
    pointer-events: none;
}
.canvas-empty {
    text-align: center;
    padding: 3rem;
}
.canvas-empty-icon {
    font-size: 3.5rem;
    margin-bottom: 1.2rem;
    opacity: 0.18;
    filter: grayscale(1);
}
.canvas-empty-text {
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-size: 1.1rem;
    color: rgba(255,255,255,0.2);
    line-height: 1.7;
}
.canvas-empty-hint {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.1);
    margin-top: 0.8rem;
}

/* ── Image Output ── */
[data-testid="stImage"] {
    border-radius: 12px !important;
    overflow: hidden !important;
}
[data-testid="stImage"] img {
    border-radius: 12px !important;
    box-shadow: 0 16px 64px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.06) !important;
    width: 100% !important;
}

/* ── Metadata Badge ── */
.meta-row {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-top: 1.2rem;
    justify-content: center;
}
.meta-badge {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 6px;
    padding: 0.3rem 0.75rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: rgba(255,255,255,0.35);
}
.meta-badge b { color: rgba(255,255,255,0.6); }

/* ── Progress / Spinner ── */
[data-testid="stSpinner"] {
    color: #a78bfa !important;
}
.stProgress > div > div {
    background: linear-gradient(90deg, #7c3aed, #ec4899) !important;
    border-radius: 4px !important;
}

/* ── Selectbox / Dropdown ── */
[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    color: #e8e4dc !important;
}
.stSelectbox label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    color: rgba(255,255,255,0.4) !important;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.06) !important; margin: 1.5rem 0 !important; }

/* ── Tooltip / info ── */
[data-testid="stTooltipIcon"] { color: rgba(255,255,255,0.2) !important; }

/* ── Sidebar Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 4px; }

/* ── Download Button ── */
[data-testid="stDownloadButton"] button {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    color: rgba(255,255,255,0.7) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.2rem !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
[data-testid="stDownloadButton"] button:hover {
    background: rgba(255,255,255,0.08) !important;
    border-color: rgba(255,255,255,0.2) !important;
    color: #fff !important;
}

/* ── Success message ── */
[data-testid="stAlert"] {
    background: rgba(167,139,250,0.08) !important;
    border: 1px solid rgba(167,139,250,0.2) !important;
    border-radius: 10px !important;
    color: rgba(255,255,255,0.7) !important;
}

/* ── Column gaps ── */
[data-testid="column"] { padding: 0 0.75rem !important; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ─────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "generated_image" not in st.session_state:
    st.session_state.generated_image = None
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""
if "gen_time" not in st.session_state:
    st.session_state.gen_time = None
if "gen_steps" not in st.session_state:
    st.session_state.gen_steps = None
if "gen_cfg" not in st.session_state:
    st.session_state.gen_cfg = None


# ─── Pipeline Loader ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline(model_id: str):
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    if device == "cpu":
        pipe.enable_attention_slicing()
    return pipe


# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Stable Diffusion · Text-to-Image</div>
    <div class="hero-title">Dream<span>Forge</span></div>
    <div class="hero-sub">Describe anything. Watch it materialise.</div>
    <div class="hero-rule"></div>
</div>
""", unsafe_allow_html=True)

# ─── Layout ───────────────────────────────────────────────────────────────────
left, right = st.columns([1, 1.1], gap="large")

with left:
    # ── Model selection ──
    st.markdown('<div class="config-card">', unsafe_allow_html=True)
    st.markdown('<div class="config-title">✦ Model</div>', unsafe_allow_html=True)
    model_choice = st.selectbox(
        "Model",
        options=[
            "runwayml/stable-diffusion-v1-5",
            "stabilityai/stable-diffusion-2-1",
            "prompthero/openjourney-v4",
        ],
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Prompt ──
    st.markdown('<div class="config-card">', unsafe_allow_html=True)
    st.markdown('<div class="config-title">✦ Prompt</div>', unsafe_allow_html=True)
    prompt = st.text_area(
        "Prompt",
        value="a majestic silver wolf standing on a mountain peak at dusk, cinematic lighting, hyperrealistic, 8k",
        height=130,
        placeholder="Describe your vision with detail — style, mood, lighting, medium…",
        label_visibility="collapsed",
    )

    st.markdown('<div style="height:0.5rem"></div>', unsafe_allow_html=True)

    neg_prompt = st.text_area(
        "Negative Prompt",
        value="blurry, low quality, distorted, ugly, deformed, watermark",
        height=75,
        placeholder="What to avoid…",
        label_visibility="collapsed",
    )
    st.caption("↑ Negative Prompt (optional)")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Generation settings ──
    st.markdown('<div class="config-card">', unsafe_allow_html=True)
    st.markdown('<div class="config-title">✦ Parameters</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        steps = st.slider("Inference Steps", min_value=10, max_value=100, value=30, step=5)
    with c2:
        guidance = st.slider("Guidance Scale", min_value=1.0, max_value=20.0, value=7.5, step=0.5)

    c3, c4 = st.columns(2)
    with c3:
        width = st.select_slider("Width", options=[256, 384, 512, 640, 768], value=512)
    with c4:
        height_img = st.select_slider("Height", options=[256, 384, 512, 640, 768], value=512)

    seed = st.number_input("Seed (−1 = random)", min_value=-1, max_value=2**32 - 1, value=-1)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Generate ──
    generate_btn = st.button("✦  Generate Image", use_container_width=True)

# ─── Output Canvas ────────────────────────────────────────────────────────────
with right:
    if st.session_state.generated_image is None:
        st.markdown("""
        <div class="canvas-wrap">
            <div class="canvas-empty">
                <div class="canvas-empty-icon">🎨</div>
                <div class="canvas-empty-text">Your creation will appear here.<br>Enter a prompt and press Generate.</div>
                <div class="canvas-empty-hint">→ 512 × 512 · SD v1.5 · CUDA</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="canvas-wrap">', unsafe_allow_html=True)
        st.image(st.session_state.generated_image, use_container_width=True)

        # Metadata badges
        badges = ""
        if st.session_state.last_prompt:
            short_prompt = (st.session_state.last_prompt[:42] + "…") if len(st.session_state.last_prompt) > 45 else st.session_state.last_prompt
            badges += f'<div class="meta-badge"><b>Prompt</b> {short_prompt}</div>'
        if st.session_state.gen_steps:
            badges += f'<div class="meta-badge"><b>Steps</b> {st.session_state.gen_steps}</div>'
        if st.session_state.gen_cfg:
            badges += f'<div class="meta-badge"><b>CFG</b> {st.session_state.gen_cfg}</div>'
        if st.session_state.gen_time:
            badges += f'<div class="meta-badge"><b>Time</b> {st.session_state.gen_time:.1f}s</div>'

        st.markdown(f'<div class="meta-row">{badges}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div style="height:0.8rem"></div>', unsafe_allow_html=True)

        # Download button
        buf = io.BytesIO()
        st.session_state.generated_image.save(buf, format="PNG")
        st.download_button(
            label="↓  Download PNG",
            data=buf.getvalue(),
            file_name="dreamforge_output.png",
            mime="image/png",
            use_container_width=True,
        )

# ─── Generation Logic ──────────────────────────────────────────────────────────
if generate_btn:
    if not prompt.strip():
        st.error("Please enter a prompt to generate an image.")
    else:
        with right:
            with st.spinner("Materialising your vision…"):
                # Load model
                if st.session_state.pipeline is None or st.session_state.get("loaded_model") != model_choice:
                    progress_bar = st.progress(0, text="Loading model weights…")
                    pipe = load_pipeline(model_choice)
                    st.session_state.pipeline = pipe
                    st.session_state.loaded_model = model_choice
                    progress_bar.progress(100, text="Model ready ✦")
                    time.sleep(0.5)
                    progress_bar.empty()

                pipe = st.session_state.pipeline

                # Seed
                generator = None
                if seed != -1:
                    generator = torch.Generator(
                        device="cuda" if torch.cuda.is_available() else "cpu"
                    ).manual_seed(int(seed))

                # Inference
                t0 = time.time()
                result = pipe(
                    prompt,
                    negative_prompt=neg_prompt if neg_prompt.strip() else None,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    width=width,
                    height=height_img,
                    generator=generator,
                )
                elapsed = time.time() - t0

                img = result.images[0]
                st.session_state.generated_image = img
                st.session_state.last_prompt = prompt
                st.session_state.gen_time = elapsed
                st.session_state.gen_steps = steps
                st.session_state.gen_cfg = guidance

        st.rerun()