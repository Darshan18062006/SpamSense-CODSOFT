"""
SMS Spam Classifier - Model Training Script
Trains Naive Bayes, Logistic Regression, and SVM models using TF-IDF features
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import nltk
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

import re

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def clean_text(text):
    """Clean and preprocess SMS text."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\b\d+\b', ' num ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [STEMMER.stem(t) for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return ' '.join(tokens)


def load_dataset():
    """Load the SMS spam dataset from Kaggle or local file."""
    local_paths = [
        os.path.join(os.path.dirname(__file__), '..', 'data', 'spam.csv'),
        os.path.join(os.path.dirname(__file__), '..', 'data', 'SMSSpamCollection'),
    ]

    for path in local_paths:
        if os.path.exists(path):
            print(f"[INFO] Loading dataset from: {path}")
            try:
                if path.endswith('.csv'):
                    df = pd.read_csv(path, encoding='latin-1')
                    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
                else:
                    df = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'])
                return df
            except Exception as e:
                print(f"[WARN] Failed to load {path}: {e}")

    # Try kagglehub
    try:
        print("[INFO] Downloading dataset from Kaggle...")
        import kagglehub
        path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
        print(f"[INFO] Dataset downloaded to: {path}")

        for root, dirs, files in os.walk(path):
            for file in files:
                fp = os.path.join(root, file)
                if file.endswith('.csv'):
                    df = pd.read_csv(fp, encoding='latin-1')
                    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
                    return df
                elif 'spam' in file.lower():
                    df = pd.read_csv(fp, sep='\t', header=None, names=['label', 'text'],
                                     encoding='latin-1')
                    return df

    except Exception as e:
        print(f"[WARN] Kaggle download failed: {e}")

    # Fallback: create synthetic dataset
    print("[INFO] Using synthetic dataset for demonstration...")
    spam_msgs = [
        "WINNER!! As a valued network customer you have been selected to receive a 900 prize reward!",
        "Urgent! Your mobile number has won a 1000 prize. Call now to claim.",
        "Free entry in 2 a weekly comp to win FA Cup final tkts. Text FA to 87121",
        "You have won a Nokia 6610! To claim call 09064012160",
        "URGENT! You have won a 1 week FREE membership in our 100000 Prize Jackpot!",
        "Congratulations ur awarded 500 of CD vouchers or 125gift guaranteed & Free entry",
        "England v Macedonia - dont miss the goals/team news. Txt ur national team to 87077",
        "XXX dating service. Text SEXY to 89155 to meet local singles",
        "Click here for free ringtones www.mobile-club.com",
        "Get cash quickly! Bad credit OK. Visit our site now!",
    ] * 25

    ham_msgs = [
        "Hey, are you free tonight? Want to grab dinner?",
        "Can you send me the report before the meeting?",
        "I'll be home by 6pm. Pick up some milk please.",
        "Happy birthday! Hope your day is amazing.",
        "Don't forget we have a call at 3pm tomorrow.",
        "Thanks for dinner last night, it was lovely.",
        "Call me when you get a chance. Nothing urgent.",
        "Running 10 minutes late, see you soon.",
        "Did you watch the game last night? Incredible!",
        "Could you review my pull request when you have time?",
    ] * 55

    labels = ['spam'] * len(spam_msgs) + ['ham'] * len(ham_msgs)
    texts = spam_msgs + ham_msgs

    df = pd.DataFrame({'label': labels, 'text': texts})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def extract_features(text):
    """Extract additional hand-crafted features."""
    features = {
        'text_length': len(text),
        'num_uppercase': sum(1 for c in text if c.isupper()),
        'num_exclamation': text.count('!'),
        'num_question': text.count('?'),
        'num_digits': sum(1 for c in text if c.isdigit()),
        'has_url': int(bool(re.search(r'http|www|\.com|\.net', text, re.I))),
        'has_phone': int(bool(re.search(r'\b\d{10,}\b', text))),
        'has_currency': int(bool(re.search(r'[£$€]|\b(prize|win|cash|free)\b', text, re.I))),
        'word_count': len(text.split()),
    }
    return features


def train_all_models():
    """Train and evaluate all models, save results."""
    print("\n" + "="*60)
    print("  SMS SPAM CLASSIFIER - MODEL TRAINING")
    print("="*60)

    # Load data
    df = load_dataset()
    print(f"\n[INFO] Dataset loaded: {len(df)} messages")
    print(f"[INFO] Label distribution:\n{df['label'].value_counts().to_string()}")

    # Clean text
    print("\n[INFO] Preprocessing text...")
    df['clean_text'] = df['text'].apply(clean_text)
    df['label_binary'] = (df['label'] == 'spam').astype(int)

    X = df['clean_text']
    y = df['label_binary']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    # Models to train
    model_configs = {
        'naive_bayes': {
            'name': 'Naive Bayes',
            'model': MultinomialNB(alpha=0.1),
            'color': '#6C63FF'
        },
        'logistic_regression': {
            'name': 'Logistic Regression',
            'model': LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            'color': '#FF6584'
        },
        'svm': {
            'name': 'Support Vector Machine',
            'model': LinearSVC(C=1.0, max_iter=2000, random_state=42),
            'color': '#43E97B'
        }
    }

    results = {}
    best_model_key = None
    best_f1 = 0

    for key, config in model_configs.items():
        print(f"\n[INFO] Training {config['name']}...")

        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=8000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )),
            ('clf', config['model'])
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Cross-validation
        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='f1')

        results[key] = {
            'name': config['name'],
            'color': config['color'],
            'accuracy': round(acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1_score': round(f1 * 100, 2),
            'cv_mean': round(cv_scores.mean() * 100, 2),
            'cv_std': round(cv_scores.std() * 100, 2),
            'confusion_matrix': cm,
        }

        print(f"  ✓ Accuracy:  {acc*100:.2f}%")
        print(f"  ✓ Precision: {prec*100:.2f}%")
        print(f"  ✓ Recall:    {rec*100:.2f}%")
        print(f"  ✓ F1-Score:  {f1*100:.2f}%")
        print(f"  ✓ CV F1:     {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

        # Save individual model
        joblib.dump(pipeline, os.path.join(MODEL_DIR, f'{key}_pipeline.pkl'))

        if f1 > best_f1:
            best_f1 = f1
            best_model_key = key

    # Save best model separately
    best_pipeline = joblib.load(os.path.join(MODEL_DIR, f'{best_model_key}_pipeline.pkl'))
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, 'best_model_pipeline.pkl'))

    # Save results
    results['best_model'] = best_model_key
    results['dataset_stats'] = {
        'total': len(df),
        'spam': int(df['label'].value_counts().get('spam', 0)),
        'ham': int(df['label'].value_counts().get('ham', 0)),
        'train_size': len(X_train),
        'test_size': len(X_test),
    }

    with open(os.path.join(MODEL_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  ✅ TRAINING COMPLETE!")
    print(f"  🏆 Best Model: {model_configs[best_model_key]['name']} (F1: {best_f1*100:.2f}%)")
    print(f"  📁 Models saved to: {MODEL_DIR}")
    print(f"{'='*60}\n")

    return results


if __name__ == '__main__':
    train_all_models()
