import torch
from torch.optim import AdamW
from transformers import get_scheduler
from model_utils import SentimentClassifier, get_model_and_tokenizer, train_model, eval_model
from data_preprocessing import prepare_data
import os
import argparse

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 1  # Original setting
LEARNING_RATE = 2e-5  # Original setting
MODELS = {
    "BERT": "bert-base-uncased",
    "DistilBERT": "distilbert-base-uncased",
    "TinyBERT": "prajjwal1/bert-tiny"
}

def main(data_path):
    print("🚀 Loading data...")
    train_loader, val_loader, test_loader, class_weights = prepare_data(data_path)
    results = {}
    for name, model_name in MODELS.items():
        print(f"\n🧠 Training Model: {name}")
        base_model, _ = get_model_and_tokenizer(model_name)
        model = SentimentClassifier(base_model).to(DEVICE)
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
        num_training_steps = EPOCHS * len(train_loader)
        scheduler = get_scheduler(
            "linear",
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=num_training_steps
        )
        train_model(model, train_loader, val_loader, optimizer, scheduler, DEVICE, class_weights, EPOCHS, patience=0)  # Disable early stopping
        acc, precision, recall, f1 = eval_model(model, test_loader, DEVICE)
        results[name] = {
            "Accuracy": acc,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        }
        save_path = f"models/best_{model_name.split('/')[-1]}.pt"
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"✅ {name} model trained and saved to {save_path}\n")
    print("📊 Final Evaluation Results:")
    for model, metrics in results.items():
        print(f"\nModel: {model}")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data/flipkart_product_5k.csv', help='Path to the dataset')
    args = parser.parse_args()
    main(args.data_path)