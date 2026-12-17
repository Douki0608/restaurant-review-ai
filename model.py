"""Local CPU text sentiment: English RoBERTa and Vietnamese ViSoBERT."""
import json
import re
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
VI_MODEL_DIR = MODEL_DIR / "vi"
LABELS = {"positive", "neutral", "negative"}


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    exponentials = np.exp(logits - np.max(logits))
    return exponentials / exponentials.sum()


def preprocess(text):
    return " ".join(
        "@user" if word.startswith("@") and len(word) > 1
        else "http" if word.startswith("http") else word
        for word in text.split()
    )


class SentimentModel:
    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        required = ("config.json", "tokenizer.json", "model_quantized.onnx")
        if any(not (model_dir / name).is_file() for name in required):
            raise FileNotFoundError(f"Model missing in {model_dir}. Run python download_model.py "
                                    "(and python convert_vi_model.py for Vietnamese) first.")

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(i)].lower() for i in range(3)]
        if set(self.labels) != LABELS:
            raise ValueError(f"Unexpected labels: {self.labels}")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def analyze(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter some text.")
        if len(text) > 1000:
            raise ValueError("Use at most 1000 characters.")
        encoded = self.tokenizer.encode(preprocess(text))
        arrays = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
        }
        inputs = {item.name: arrays[item.name] for item in self.session.get_inputs()}
        logits = self.session.run(None, inputs)[0][0]
        probabilities = softmax(logits)
        scores = {label: float(p) for label, p in zip(self.labels, probabilities)}
        prediction = max(scores, key=scores.get)
        return prediction, scores


# Letters used in Vietnamese but not in English.
VIETNAMESE_CHARS = re.compile(
    "[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", re.IGNORECASE)
# Common Vietnamese words typed without accents ("mon an ngon qua").
VIETNAMESE_WORDS = {
    # Words that are also English ("an", "do", "it") are left out on purpose.
    "khong", "ko", "rat", "qua", "ngon", "mon", "quan", "nhan", "vien", "phuc", "vu", "gia",
    "dat", "nhung", "va", "cua", "minh", "toi", "lam", "duoc", "nay", "thi", "cung", "nhieu",
    "hoi", "chua", "lai", "nuoc", "pho", "bun", "banh", "te", "ngot", "nguoi",
}


def detect_language(text):
    """Return "vi" for Vietnamese, otherwise "en"."""
    if VIETNAMESE_CHARS.search(text):
        return "vi"
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(word in VIETNAMESE_WORDS for word in words)
    return "vi" if words and hits >= max(2, len(words) // 3) else "en"


class BilingualSentimentModel:
    """Send Vietnamese text to ViSoBERT and other text to the English model."""

    def __init__(self):
        self.models = {"en": SentimentModel(MODEL_DIR), "vi": SentimentModel(VI_MODEL_DIR)}

    def analyze(self, text):
        """Return (prediction, scores, language)."""
        language = detect_language(text)
        prediction, scores = self.models[language].analyze(text)
        return prediction, scores, language
