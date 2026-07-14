# 🎭 Sentiment Analysis with BERT, DistilBERT & TinyBERT

A fine-tuned transformer-based sentiment analysis system trained on Flipkart product reviews. Classifies text into **Positive**, **Neutral**, or **Negative** sentiment using three pre-trained BERT-family models.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Models](#models)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
  - [Running Inference](#running-inference)
  - [Training from Scratch](#training-from-scratch)
- [Dataset](#dataset)
- [Results](#results)
- [Requirements](#requirements)

---

## Overview

This project fine-tunes three transformer models for 3-class sentiment classification:

- **Negative** → Critical or dissatisfied reviews
- **Neutral** → Mixed or indifferent reviews
- **Positive** → Satisfied or praising reviews

The pipeline includes custom text preprocessing, class-weighted loss to handle imbalanced data, and post-prediction rule-based corrections (negation handling, "but"-clause detection).

---

## Models

| Model | Base Checkpoint | Size | Speed |
|---|---|---|---|
| **BERT** | `bert-base-uncased` | ~417 MB | Slow |
| **DistilBERT** | `distilbert-base-uncased` | ~253 MB | Fast ⚡ |
| **TinyBERT** | `prajjwal1/bert-tiny` | ~17 MB | Fastest 🚀 |

> Model weights are stored via **Git LFS**. They are automatically downloaded when you clone the repo (requires Git LFS installed).

---

## Project Structure

```
sentiment_analysis_project/
│
├── models/                         # Trained model checkpoints (Git LFS)
│   ├── best_bert-base-uncased.pt
│   ├── best_distilbert-base-uncased.pt
│   └── best_bert-tiny.pt
│
├── data/                           # Dataset files
│   ├── flipkart_product_5k.csv     # 5,000 sample dataset
│   └── flipkart_product_subset.csv # Full subset dataset
│
├── eda/                            # Exploratory data analysis outputs
│   ├── sentiment_distribution.png
│   ├── positive_wordcloud.png
│   └── negative_wordcloud.png
│
├── images/                         # Screenshots / demo images
│
├── inference.py                    # Run predictions interactively
├── train_sentiment_models.py       # Train all three models
├── model_utils.py                  # Model architecture, training & eval loops
├── data_preprocessing.py           # Text cleaning & data loading
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ayo288888/sentiment_analysis.git
cd sentiment_analysis
```

> ⚠️ **Git LFS required** to download the model `.pt` files:
> ```bash
> git lfs install
> git lfs pull
> ```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Running Inference

Run the interactive sentiment predictor:

```bash
python inference.py
```

You'll be prompted to:
1. **Choose a model** — `BERT`, `DistilBERT` (default), or `TinyBERT`
2. **Enter reviews** — one per line, press Enter twice to finish

**Example session:**
```
🤖 Choose model (BERT / DistilBERT / TinyBERT) [default: DistilBERT]: distilbert

📝 Enter reviews (one per line). Press Enter twice to finish:
The product quality is amazing and delivery was fast!
It stopped working after a week, very disappointed.

🔍 Predicting sentiments...
Review: The product quality is amazing and delivery was fast!
Predicted Sentiment: Positive

Review: It stopped working after a week, very disappointed.
Predicted Sentiment: Negative
```

You can also use the `batch_predict_sentiments()` function programmatically:

```python
from inference import batch_predict_sentiments

reviews = [
    "Absolutely love this product!",
    "Not what I expected, quite disappointed.",
    "It's okay, nothing special."
]

predictions = batch_predict_sentiments(reviews, model_name="DistilBERT")
```

---

### Training from Scratch

To retrain all three models on your own data:

```bash
python train_sentiment_models.py --data_path data/flipkart_product_5k.csv
```

**Training config (in `train_sentiment_models.py`):**
- Epochs: `3`
- Learning rate: `2e-5`
- Optimizer: `AdamW`
- Scheduler: Linear warmup
- Loss: Cross-entropy with class weights (handles class imbalance)

Trained checkpoints are saved to `models/best_<model_name>.pt`.

---

## Dataset

The models were trained on **Flipkart product reviews**, a dataset of customer reviews labelled by sentiment.

| File | Rows | Description |
|---|---|---|
| `flipkart_product_5k.csv` | ~5,000 | Used for training |
| `flipkart_product_subset.csv` | ~3,000 | Validation/test subset |

---

## Results

Evaluation metrics on the test set (weighted averages):

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| BERT | — | — | — | — |
| DistilBERT | — | — | — | — |
| TinyBERT | — | — | — | — |

> Fill in your results after running `train_sentiment_models.py` — they are printed at the end of training.

---

## Requirements

```
torch==2.3.0
transformers==4.41.2
imbalanced-learn==0.12.2
pandas==2.2.2
numpy==1.24.4
matplotlib==3.9.0
wordcloud==1.9.3
scikit-learn==1.2.2
nltk==3.8.1
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
