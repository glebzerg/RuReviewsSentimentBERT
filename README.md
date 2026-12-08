# Russian product review sentiment with BERT

A one-week learning project on transformers: three-class sentiment classification (negative / neutral / positive) of Russian product reviews, built step by step from tokenization to a fine-tuned model and a demo app.

The data is [RuReviews](https://huggingface.co/datasets/mteb/RuReviewsClassification), reviews of clothing and accessories from a Russian online store: 45,000 for training, 15,000 for validation and 2,048 for testing, with the three classes balanced. The model is [`DeepPavlov/rubert-base-cased`](https://huggingface.co/DeepPavlov/rubert-base-cased) (178M parameters), fine-tuned on one RTX 3050 Laptop GPU with 6 GB of memory.

## Results

All models are scored on the same test split (2,048 reviews).

| Model | Macro F1 | Accuracy |
|---|---|---|
| **Fine-tuned rubert-base-cased** | **0.768** | **0.764** |
| TF-IDF + logistic regression | 0.752 | 0.752 |
| Frozen BERT, mean pooling + logistic regression | 0.701 | 0.701 |
| Frozen BERT, [CLS] + logistic regression | 0.683 | 0.684 |

What the numbers say:

- Fine-tuning beats the frozen-BERT baselines by about 7 points, but beats TF-IDF by only 1.6. A bootstrap over the test set puts the 95% interval for that gap at −0.2 to +3.3 points, so the edge over TF-IDF is likely real but not certain.
- TF-IDF is several hundred times faster at inference (under 0.1 ms per review on a CPU, against 25 to 30 ms on a GPU) and about 100 times smaller.
- 97% of the fine-tuned model's errors involve the neutral class. It almost never confuses negative with positive (0.6% of the test set).
- A good share of the errors come from the labels themselves. In a sample of 25 errors where the model was at least 90% confident, the model looked right in roughly two thirds of the cases, for example "отвратное качество, кофта на один раз" ("awful quality, a one-wear sweater") is labeled neutral.

## What each day covers

| Notebook | Topic |
|---|---|
| [`day1_tokenization`](notebooks/day1_tokenization.ipynb) | Downloading the data, checking what the labels mean, WordPiece tokenization, choosing `max_length = 128` |
| [`day2_hidden_states`](notebooks/day2_hidden_states.ipynb) | Hidden states, [CLS] vs mean pooling, cosine similarity, a PCA map of the embeddings |
| [`day3_attention`](notebooks/day3_attention.ipynb) | Attention heatmaps for all layers and heads, attention entropy per layer, heads that track the previous token |
| [`day4_baseline`](notebooks/day4_baseline.ipynb) | Frozen BERT embeddings + logistic regression, and a TF-IDF baseline |
| [`day5_finetuning`](notebooks/day5_finetuning.ipynb) | Hand-written PyTorch training loop, dynamic padding, bf16, keeping the best epoch |
| [`day6_comparison`](notebooks/day6_comparison.ipynb) | Fine-tuned model vs baseline: metrics, confusion matrices, bootstrap interval, inference speed |
| [`day7_error_analysis`](notebooks/day7_error_analysis.ipynb) | Error types, label noise, mixed reviews, an all-caps hypothesis tested |

The notebooks are written in Russian and saved with their outputs, so they can be read on GitHub without running anything.

## Project layout

```
notebooks/            day1 … day7, in order
sentiment_model.py    loads the fine-tuned model, predict_proba(text)
app.py                Gradio demo
api.py                FastAPI service
results/              metrics, plots, comparison_results.txt, error_analysis.txt
data/                 CSV files and cached embeddings (not in git, created by day 1 and day 4)
models/               fine-tuned model and the baseline (not in git, created by day 4 and day 5)
```

## Setup

Python 3.12 on Windows, NVIDIA GPU with CUDA:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Without a GPU, install the default `torch` build instead. Everything runs on a CPU, but fine-tuning gets very slow.

To reproduce the results, run the notebooks in order. Day 1 downloads the data. Day 5 trains the model, which takes about 35 minutes on an RTX 3050 Laptop GPU.

## Demo

Both apps need the fine-tuned model in `models/rubert-base-sentiment/` (produced by day 5).

To start the Gradio web interface:

```powershell
python app.py
```

Then open http://127.0.0.1:7860.

To start the FastAPI service:

```powershell
uvicorn api:app --reload
```

Interactive docs are at http://127.0.0.1:8000/docs. Example request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json; charset=utf-8" -Body '{"text": "Отличный товар, всем рекомендую!"}'
```

```json
{"prediction": "positive", "probabilities": {"negative": 0.0036, "neutral": 0.0024, "positive": 0.994}}
```

## Using the model in code

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_dir = "models/rubert-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

inputs = tokenizer("Размер подошёл, но цвет не как на фото.", return_tensors="pt",
                   truncation=True, max_length=128)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=1)[0]

labels = ["negative", "neutral", "positive"]
print(labels[probs.argmax()], probs.tolist())
```

## Limitations

- The neutral class is the weak spot (F1 0.67). Mixed reviews ("good quality, but the size is wrong") are the hardest, and the dataset labels them inconsistently.
- The training data contains identical texts with different labels, and 56 test reviews also appear word for word in train. Cleaning the data is the obvious next step.
- Reviews longer than 128 tokens (about 2%) are truncated.
- The model has seen only clothing and accessory reviews. Other domains have not been tested.
