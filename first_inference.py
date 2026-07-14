# inference.py This will:
# Load a fine-tuned model (BERT, DistilBERT, or TinyBERT)
# Preprocess the input review
# Run inference and return a sentiment: Positive, Neutral, or Negative

import torch
from transformers import AutoTokenizer, AutoModel
from model_utils import SentimentClassifier
from data_preprocessing import clean_text
import argparse
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 64
LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
MODEL_PATHS = {
    "BERT": ("bert-base-uncased", "models/best_bert-base-uncased.pt"),
    "DistilBERT": ("distilbert-base-uncased", "models/best_distilbert-base-uncased.pt"),
    "TinyBERT": ("prajjwal1/bert-tiny", "models/best_bert-tiny.pt")
}

def load_model(model_name):
    pretrained_name, model_path = MODEL_PATHS[model_name]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    base_model = AutoModel.from_pretrained(pretrained_name)
    model = SentimentClassifier(base_model).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return tokenizer, model

def predict_sentiment(review_text, tokenizer, model, max_len):
    if not review_text.strip():
        return "Invalid"
    cleaned_review = clean_text(review_text)  # Use full clean_text function
    encoding = tokenizer.encode_plus(
        cleaned_review,
        add_special_tokens=True,
        max_length=max_len,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    input_ids = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        _, prediction = torch.max(outputs, dim=1)
    
    return LABEL_MAP[prediction.item()]

def batch_predict_sentiments(reviews, model_name="DistilBERT"):
    tokenizer, model = load_model(model_name)
    predictions = []
    print("🔍 Predicting sentiments...")
    for review in reviews:
        sentiment = predict_sentiment(review, tokenizer, model, MAX_LEN)
        predictions.append(sentiment)
        print(f"Review: {review}")
        print(f"Predicted Sentiment: {sentiment}\n")
    return predictions

def main():
    model_choice = input("🤖 Choose model (BERT / DistilBERT / TinyBERT) [default: DistilBERT]: ").strip()
    # Normalize input to match dictionary keys
    model_choice = model_choice.capitalize() if model_choice.lower() in ["bert", "distilbert", "tinybert"] else model_choice
    if model_choice not in MODEL_PATHS:
        print(f"Error: Invalid model. Using default: DistilBERT")
        model_choice = "DistilBERT"
    
    print("📝 Enter reviews (one per line). Press Enter twice to finish:")
    reviews = []
    while True:
        line = input().strip()
        if line == "":
            if reviews or input("No reviews entered. Continue with empty list? (y/n): ").lower().startswith('y'):
                break
            else:
                continue
        reviews.append(line)
    
    if not reviews:
        print("Error: No reviews provided. Exiting.")
        return
    
    batch_predict_sentiments(reviews, model_choice)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")