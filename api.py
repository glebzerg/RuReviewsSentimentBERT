"""HTTP API на FastAPI: определение тональности отзыва.

Запуск: uvicorn api:app --reload
Документация и форма для запросов: http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from sentiment_model import LABELS_EN, predict_proba

app = FastAPI(
    title="RuReviews Sentiment API",
    description="Fine-tuned DeepPavlov/rubert-base-cased: negative / neutral / positive.",
)


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, examples=["Отличный товар, всем рекомендую!"])


class PredictionResponse(BaseModel):
    prediction: str
    probabilities: dict[str, float]


@app.post("/predict")
def predict(request: PredictionRequest) -> PredictionResponse:
    probs = predict_proba(request.text)
    best = max(range(len(probs)), key=probs.__getitem__)
    return PredictionResponse(
        prediction=LABELS_EN[best],
        probabilities={label: round(p, 4) for label, p in zip(LABELS_EN, probs)},
    )
