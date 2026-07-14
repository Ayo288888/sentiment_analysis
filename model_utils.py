# model_utils.py
#Load and fine-tune BERT / DistilBERT / TinyBERT
# Handle loss computation and evaluation 
# define training loop


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer, get_scheduler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
from tqdm import tqdm

class SentimentClassifier(nn.Module):
    def __init__(self, base_model, num_classes=3):
        super(SentimentClassifier, self).__init__()
        self.base_model = base_model
        self.drop = nn.Dropout(p=0.3)
        self.out = nn.Linear(base_model.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        output = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = output.last_hidden_state[:, 0]  # Use CLS token
        return self.out(self.drop(pooled_output))

def get_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModel.from_pretrained(model_name)
    return base_model, tokenizer

def train_model(model, train_loader, val_loader, optimizer, scheduler, device, class_weights, epochs=3, patience=2):
    model = model.train()
    best_val_f1 = 0
    patience_counter = 0
    for epoch in range(epochs):
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = F.cross_entropy(outputs, labels, weight=class_weights.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        _, _, _, val_f1 = eval_model(model, val_loader, device)
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            model_name = model.base_model.config._name_or_path.split('/')[-1]
            torch.save(model.state_dict(), f"models/best_{model_name}.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
    return train_loss

def eval_model(model, dataloader, device):
    model = model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    return acc, precision, recall, f1