"""Browser-based local interface; no external inference API."""
import subprocess
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

import download_model
from image_model import IMAGE_WEIGHT, TEXT_WEIGHT, ImageSentimentModel, combine
from model import VI_MODEL_DIR, BilingualSentimentModel

st.set_page_config(page_title="Restaurant Review AI", page_icon="🍽️", layout="centered")

EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞"}
LANGUAGE = {"vi": "Vietnamese", "en": "English"}


@st.cache_resource(show_spinner=False)
def ensure_models():
    """Fetch any missing model files. Docker images already have them, so this
    only does work on hosts without a build step, such as Streamlit Cloud."""
    download_model.download()
    if not (VI_MODEL_DIR / "model_quantized.onnx").is_file():
        # Separate process, so the memory torch uses is freed when it ends.
        script = Path(__file__).resolve().parent / "convert_vi_model.py"
        subprocess.run([sys.executable, str(script)], check=True)
    return True


if not (VI_MODEL_DIR / "model_quantized.onnx").is_file():
    with st.spinner("First start: downloading the AI models. This takes a few minutes..."):
        ensure_models()
else:
    ensure_models()


@st.cache_resource
def load_text_model():
    return BilingualSentimentModel()


@st.cache_resource
def load_image_model():
    return ImageSentimentModel()


def show_scores(scores):
    for label in ("positive", "neutral", "negative"):
        st.progress(scores[label], text=f"{label.title()}: {scores[label]:.1%}")


st.title("🍽️ Restaurant Review AI")
st.caption("Local AI • Vietnamese & English text + photo • CPU inference")
st.write("Find out whether a restaurant review sounds positive, neutral, or negative. "
         "Add the review text, a photo, or both.")

with st.form("sentiment_form"):
    text = st.text_area("Review text", height=150, max_chars=1000,
                        placeholder="Phở ngon, nhân viên rất nhiệt tình! / The pho was amazing!")
    photo = st.file_uploader("Review photo (optional)", type=["jpg", "jpeg", "png", "webp"])
    submitted = st.form_submit_button("Analyze review", type="primary", use_container_width=True)

if submitted:
    image = None
    if photo is not None:
        try:
            image = Image.open(photo)
            image.load()
        except (UnidentifiedImageError, OSError):
            st.error("That file is not a readable image.")
            st.stop()

    if not text.strip() and image is None:
        st.warning("Please enter some text or upload a photo.")
    else:
        try:
            text_result = image_result = None
            with st.spinner("Analyzing review..."):
                if text.strip():
                    text_result = load_text_model().analyze(text)
                if image is not None:
                    image_result = load_image_model().analyze(image)
                prediction, scores = combine(text_result and text_result[1],
                                             image_result and image_result[1])

            st.subheader("Overall result")
            box = {"positive": st.success, "negative": st.error}.get(prediction, st.info)
            box(f"{EMOJI[prediction]} {prediction.title()}")
            if text_result:
                st.caption(f"Text language detected: {LANGUAGE[text_result[2]]}")
            st.metric("Combined confidence", f"{scores[prediction]:.1%}")
            show_scores(scores)

            if text_result and image_result:
                st.caption(f"Combined score = {TEXT_WEIGHT:.0%} text + {IMAGE_WEIGHT:.0%} photo.")
                left, right = st.columns(2)
                with left:
                    st.markdown(f"**Text:** {EMOJI[text_result[0]]} {text_result[0].title()}")
                    show_scores(text_result[1])
                with right:
                    st.markdown(f"**Photo:** {EMOJI[image_result[0]]} {image_result[0].title()}")
                    st.image(image, use_container_width=True)
                    show_scores(image_result[1])
            elif image_result:
                st.image(image, use_container_width=True)
        except Exception as exc:
            st.error(f"Unable to analyze review: {exc}")

with st.expander("Example inputs"):
    st.write("Positive: The steak was cooked perfectly and the service was excellent!")
    st.write("Neutral: We visited on Tuesday evening and ordered two dishes.")
    st.write("Negative: The soup was cold and we waited an hour for our food.")
    st.write("Tích cực: Món ăn ngon, nhân viên phục vụ rất nhiệt tình.")
    st.write("Trung lập: Tôi gọi hai bát bún bò.")
    st.write("Tiêu cực: Phở nguội và quá mặn, chờ cả tiếng mới có.")

st.divider()
st.caption("Text models: 5CD-AI ViSoBERT (Vietnamese), CardiffNLP Twitter RoBERTa (English). Photo model: OpenAI CLIP ViT-B/32 (zero-shot). "
           "RoBERTa and CLIP are quantized ONNX conversions by Xenova; ViSoBERT is converted to ONNX at build time. Predictions may be wrong, especially for "
           "sarcasm, mixed opinions, or photos that do not show the food clearly. "
           "Long input may be truncated to 512 tokens.")
