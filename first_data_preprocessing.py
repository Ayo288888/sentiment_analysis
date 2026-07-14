import pandas as pd
import re
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os
import nltk

# Hardcoded stopwords as fallback
HARDCODED_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
    'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as',
    'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
    'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further',
    'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any',
    'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
    'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can',
    'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm',
    'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn',
    "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
    'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't",
    'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}

# Initialize stopwords with fallback
try:
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
except (ImportError, LookupError):
    print("NLTK stopwords not available. Using hardcoded stopwords.")
    stop_words = HARDCODED_STOPWORDS

# Hyperparameters
MAX_LEN = 64
BATCH_SIZE = 32

class ReviewDataset(Dataset):
    def __init__(self, reviews, labels, model_name, max_len):
        self.reviews = reviews
        self.labels = labels
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, item):
        review = str(self.reviews[item])
        label = self.labels[item]
        encoding = self.tokenizer.encode_plus(
            review,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'review_text': review,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text.strip()

def encode_labels(star_rating):
    try:
        rating = int(star_rating)
        if rating >= 4:
            return 2  # Positive
        elif rating == 3:
            return 1  # Neutral
        else:
            return 0  # Negative
    except:
        return None

def perform_eda(df, output_dir="eda"):
    os.makedirs(output_dir, exist_ok=True)
    # Sentiment distribution
    df['label'].value_counts().plot(kind='bar', title='Sentiment Distribution')
    plt.savefig(f"{output_dir}/sentiment_distribution.png")
    plt.close()
    # Word cloud for positive reviews
    positive_reviews = df[df['label'] == 2]['cleaned_review'].str.cat(sep=' ')
    if positive_reviews.strip():
        wordcloud = WordCloud(width=800, height=400).generate(positive_reviews)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.savefig(f"{output_dir}/positive_wordcloud.png")
        plt.close()
    # Word cloud for negative reviews
    negative_reviews = df[df['label'] == 0]['cleaned_review'].str.cat(sep=' ')
    if negative_reviews.strip():
        wordcloud = WordCloud(width=800, height=400).generate(negative_reviews)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.savefig(f"{output_dir}/negative_wordcloud.png")
        plt.close()

def prepare_data(file_path, model_name='bert-base-uncased'):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(file_path, encoding='utf-8-sig')  # Handle BOM
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding='latin1')  # Fallback
    df.dropna(subset=['Review', 'Rate'], inplace=True)
    df['cleaned_review'] = df['Review'].apply(clean_text)
    df['label'] = df['Rate'].apply(encode_labels)
    df = df[df['cleaned_review'].notnull() & df['label'].notnull()]
    if df.empty:
        raise ValueError("No valid data after preprocessing")
    perform_eda(df)
    print("Sentiment Distribution:")
    print(df['label'].value_counts())
    X = df['cleaned_review'].values
    y = df['label'].values
    class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    train_dataset = ReviewDataset(X_train, y_train, model_name, MAX_LEN)
    val_dataset = ReviewDataset(X_val, y_val, model_name, MAX_LEN)
    test_dataset = ReviewDataset(X_test, y_test, model_name, MAX_LEN)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    return train_loader, val_loader, test_loader, torch.tensor(class_weights, dtype=torch.float)