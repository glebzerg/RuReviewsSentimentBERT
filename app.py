"""Демо-приложение на Gradio: определение тональности отзыва.

Запуск: python app.py, затем открыть http://127.0.0.1:7860
"""
import gradio as gr

from sentiment_model import LABELS_RU, predict_proba


def predict_sentiment(text: str) -> dict[str, float] | None:
    """Возвращает {класс: вероятность} — компонент gr.Label рисует из этого полоски."""
    if not text or not text.strip():
        return None
    return dict(zip(LABELS_RU, predict_proba(text)))


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=4, label="Отзыв", placeholder="Введите текст отзыва о товаре..."),
    outputs=gr.Label(num_top_classes=3, label="Тональность"),
    title="Тональность отзывов: дообученный BERT",
    description=(
        "Модель DeepPavlov/rubert-base-cased, дообученная на 45 000 отзывах RuReviews "
        "(test macro F1 = 0.768). Определяет: негатив, нейтрально или позитив."
    ),
    examples=[
        ["Отличный товар, всем рекомендую!"],
        ["Ужасное качество, деньги на ветер."],
        ["Размер подошёл, но цвет не как на фото."],
        ["Посылка шла два месяца, продавец не отвечает."],
        ["Ну спасибо, ждала всего три месяца."],
    ],
    flagging_mode="never",  # без кнопки Flag, которая сохраняет примеры в папку на диске
)

if __name__ == "__main__":
    demo.launch()
