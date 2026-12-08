"""Загрузка дообученной модели и предсказание тональности.

Общий код для app.py (Gradio) и api.py (FastAPI): модель загружается один раз при импорте.
"""
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "models" / "rubert-base-sentiment"
MAX_LENGTH = 128

LABELS_RU = ["негатив", "нейтрально", "позитив"]
LABELS_EN = ["negative", "neutral", "positive"]

if not MODEL_DIR.exists():
    raise FileNotFoundError(
        f"Модель не найдена в {MODEL_DIR}. "
        "Сначала обучите её ноутбуком notebooks/day5_finetuning.ipynb."
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()


def predict_proba(text: str) -> list[float]:
    """Вероятности классов [негатив, нейтрально, позитив] для одного текста."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=1)[0].tolist()
