---
title: Restaurant Review AI
emoji: 🍽️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 8000
pinned: false
short_description: Restaurant review sentiment from text and photo
---

# Sentiment AI — source code starter

A local Vietnamese + English restaurant-review sentiment classifier using Streamlit and ONNX Runtime. It reads Vietnamese review text with ViSoBERT (converted to ONNX by `convert_vi_model.py`), English text with quantized RoBERTa and the review photo with quantized CLIP (zero-shot), then combines them: 70% text + 30% photo (`TEXT_WEIGHT` / `IMAGE_WEIGHT` in `image_model.py`). Edit `PROMPTS` in `image_model.py` to change what the photo model looks for. No API key or GPU is required. The source is complete; the Dockerfile, compose.yaml and .dockerignore are deliberately left for the Docker learning exercise.

## Run locally without Docker (optional)

Use Python 3.12. From this folder:

```
python -m venv .venv
```

Activate `.venv` (PowerShell: `.\.venv\Scripts\Activate.ps1`; Linux/macOS: `source .venv/bin/activate`). Then:

```
python -m pip install -r requirements.txt
python download_model.py
python -m pip install -r requirements-convert.txt
python convert_vi_model.py
python test_model.py
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8000 --browser.gatherUsageStats=false
```

Open http://localhost:8000. Internet is needed to install dependencies and download model files, not to perform inference.

## Docker assignment

Create `Dockerfile`, `compose.yaml` and `.dockerignore` following the accompanying tutorial. Use Python 3.12, install requirements, run download_model.py during build, then launch Streamlit on container port 8000 bound to 0.0.0.0. Map the host port to container port 8000, preferably on 127.0.0.1.

After adding those files, the teacher can start Docker and run `docker compose up --build` in the extracted folder. Open http://localhost:8000 (or the edited host port). Stop with Ctrl+C and `docker compose down`.

## Model attribution

Original model: https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest
ONNX conversion: https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/tree/f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445

Vietnamese text model: https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert (revision d7738b85200272f10ba8b048d80236c8c582b581). The model card lists no license.

Image model: https://huggingface.co/openai/clip-vit-base-patch32
ONNX conversion: https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523

The downloaded weights are not bundled in this source archive. Review upstream model terms before redistributing weights or a prebuilt image. The model is primarily English and can misinterpret sarcasm, ambiguity and mixed opinions. Confidence scores are not guaranteed accuracy.
