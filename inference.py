print("Starting script execution...")  # Debug print to confirm script starts

import torch
print("Imported torch")  # Debug print after torch import

import re
from transformers import AutoTokenizer, AutoModel
print("Imported transformers")  # Debug print after transformers import

from model_utils import SentimentClassifier
from data_preprocessing import clean_text
import argparse
import os
import nltk
from nltk.corpus import stopwords
print("Imported all other modules")  # Debug print after remaining imports

# Download NLTK stopwords if not already available (though not used due to hardcoded preference)
try:
    nltk.download('stopwords', quiet=True)
except Exception as e:
    print(f"Error downloading NLTK stopwords: {e}")
    print("Ensure NLTK stopwords are available for better preprocessing (though hardcoded stopwords are used).")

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
    cleaned_review = clean_text(review_text)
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
    
    sentiment = LABEL_MAP[prediction.item()]
    words = review_text.lower().split()
    has_negation = any(neg in words for neg in ["not", "no", "never", "n't", "dont", "don't"])

    positive_indicators = [
        "like", "happy", "cute", "great", "good", "love", "high", "quality",
        "amazing", "enjoy", "excellent", "thanks", "thank", "appreciate",
        "helpful", "perfect", "turned out", "well", "beautiful", "terrific"
    ]
    negative_indicators = [
        "dislike", "hate", "bad", "poor", "terrible", "stopped", "tight",
        "can't wear", "cant wear", "slow", "limited", "frustrating", "difficult",
        "dont like", "don't like"
    ]

    # Idiomatic rule
    if "not that bad" in review_text.lower():
        return "Positive"

    # Prioritize clause after 'but'
    if "but" in words:
        but_index = words.index("but")
        after_but_clause = " ".join(words[but_index + 1:])
        if any(neg in after_but_clause for neg in negative_indicators) or \
           re.search(r"(not|no|never|n't|dont|don't)\s+(like|love|want|enjoy|good|great|happy)", after_but_clause):
            sentiment = "Negative"
        elif any(pos in after_but_clause for pos in positive_indicators):
            sentiment = "Positive"
        else:
            sentiment = "Neutral"

    # Enhanced negation handling
    elif has_negation:
        for i, word in enumerate(words):
            if word in ["not", "no", "never", "n't", "dont", "don't"] and i + 1 < len(words):
                next_word = words[i + 1]
                # Handle "not that nice" explicitly
                if next_word == "that" and i + 2 < len(words) and words[i + 2] in ["nice", "good", "great", "happy", "cute"]:
                    sentiment = "Negative"
                elif next_word in positive_indicators:
                    sentiment = "Negative"

    # Override Negative prediction if no negation and positive indicators present
    elif not has_negation and sentiment == "Negative":
        if any(indicator in words for indicator in positive_indicators):
            sentiment = "Positive"

    return sentiment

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
    print("Entered main() function")  # Debug print to confirm main() is called
    valid_models = {
        "bert": "BERT",
        "distilbert": "DistilBERT",
        "tinybert": "TinyBERT"
    }

    model_input = input("🤖 Choose model (BERT / DistilBERT / TinyBERT) [default: DistilBERT]: ").strip().lower()
    model_choice = valid_models.get(model_input, "DistilBERT")

    if model_input not in valid_models:
        print("Error: Invalid model. Using default: DistilBERT")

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

    print(f"Collected reviews: {reviews}")
    batch_predict_sentiments(reviews, model_name=model_choice)

if __name__ == "__main__":  # Corrected typo from _name_ to __name__
    try:
        print("Calling main()...")  # Debug print before calling main()
        main()
    except Exception as e:
        print(f"Error: {e}")



