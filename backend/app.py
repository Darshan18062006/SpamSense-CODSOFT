"""
SMS Spam Classifier - Flask Backend API
"""

import os
import sys
import json
import joblib
import re
import time
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

# Loaded models cache
_models = {}
_results = {}

# ─── NLTK / preprocessing ───────────────────────────────────────────────────
import nltk
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    STOP_WORDS = set(stopwords.words('english'))
    STEMMER = PorterStemmer()
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False
    STOP_WORDS = set()
    STEMMER = None


def clean_text(text):
    """Replicate the same preprocessing used during training."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\b\d+\b', ' num ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if NLTK_AVAILABLE and STEMMER:
        tokens = text.split()
        tokens = [STEMMER.stem(t) for t in tokens if t not in STOP_WORDS and len(t) > 1]
        return ' '.join(tokens)
    return text


def get_text_features(text):
    """Extract interpretable features from raw text."""
    return {
        'length': len(text),
        'uppercase_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
        'exclamation_count': text.count('!'),
        'has_url': bool(re.search(r'http|www|\.com|\.net|\.org', text, re.I)),
        'has_phone': bool(re.search(r'\b\d{10,}\b', text)),
        'has_currency_words': bool(re.search(
            r'[£$€]|\b(prize|win|cash|free|claim|reward|bonus|offer|urgent)\b', text, re.I
        )),
        'digit_ratio': sum(1 for c in text if c.isdigit()) / max(len(text), 1),
        'word_count': len(text.split()),
    }


# ─── Model Loading ───────────────────────────────────────────────────────────

def load_models():
    """Load all trained models from disk."""
    global _models, _results

    if _models:
        return True

    results_path = os.path.join(MODEL_DIR, 'results.json')
    if not os.path.exists(results_path):
        return False

    with open(results_path) as f:
        _results = json.load(f)

    model_keys = ['naive_bayes', 'logistic_regression', 'svm']
    for key in model_keys:
        model_path = os.path.join(MODEL_DIR, f'{key}_pipeline.pkl')
        if os.path.exists(model_path):
            _models[key] = joblib.load(model_path)

    best_path = os.path.join(MODEL_DIR, 'best_model_pipeline.pkl')
    if os.path.exists(best_path):
        _models['best'] = joblib.load(best_path)

    return bool(_models)


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')


@app.route('/api/status', methods=['GET'])
def status():
    """Check if models are trained and loaded."""
    loaded = load_models()
    return jsonify({
        'models_ready': loaded,
        'models_available': list(_models.keys()) if loaded else [],
        'results': _results if loaded else None
    })


@app.route('/api/train', methods=['POST'])
def train():
    """Trigger model training."""
    try:
        from train_model import train_all_models
        results = train_all_models()
        # Reload models
        global _models, _results
        _models = {}
        _results = {}
        load_models()
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict spam/ham for a given message."""
    if not load_models():
        return jsonify({'error': 'Models not trained yet. Please train first.'}), 503

    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'error': 'No message provided'}), 400

    raw_text = data['message'].strip()
    if not raw_text:
        return jsonify({'error': 'Message is empty'}), 400

    model_key = data.get('model', 'best')
    if model_key not in _models:
        model_key = 'best' if 'best' in _models else list(_models.keys())[0]

    model = _models[model_key]
    clean = clean_text(raw_text)

    start = time.time()
    prediction = model.predict([clean])[0]
    elapsed = (time.time() - start) * 1000

    # Confidence score
    confidence = None
    try:
        proba = model.predict_proba([clean])[0]
        confidence = round(float(max(proba)) * 100, 1)
        spam_prob = round(float(proba[1]) * 100, 1)
        ham_prob = round(float(proba[0]) * 100, 1)
    except AttributeError:
        # LinearSVC doesn't support predict_proba; use decision_function
        try:
            score = model.decision_function([clean])[0]
            # Sigmoid approximation
            spam_prob = round(float(1 / (1 + np.exp(-score))) * 100, 1)
            ham_prob = round(100 - spam_prob, 1)
            confidence = max(spam_prob, ham_prob)
        except Exception:
            spam_prob = 100.0 if prediction == 1 else 0.0
            ham_prob = 100 - spam_prob
            confidence = 95.0

    features = get_text_features(raw_text)

    # Spam indicators
    indicators = []
    if features['has_url']:
        indicators.append({'label': 'Contains URL', 'risk': 'high'})
    if features['has_phone']:
        indicators.append({'label': 'Contains phone number', 'risk': 'medium'})
    if features['has_currency_words']:
        indicators.append({'label': 'Prize/money language', 'risk': 'high'})
    if features['exclamation_count'] > 1:
        indicators.append({'label': f"{features['exclamation_count']} exclamation marks", 'risk': 'medium'})
    if features['uppercase_ratio'] > 0.3:
        indicators.append({'label': 'Excessive capitals', 'risk': 'medium'})
    if features['digit_ratio'] > 0.1:
        indicators.append({'label': 'Many digits', 'risk': 'low'})

    label = 'spam' if prediction == 1 else 'ham'

    return jsonify({
        'message': raw_text,
        'prediction': label,
        'is_spam': bool(prediction == 1),
        'confidence': confidence,
        'spam_probability': spam_prob,
        'ham_probability': ham_prob,
        'model_used': model_key,
        'processing_time_ms': round(elapsed, 2),
        'indicators': indicators,
        'features': {
            'word_count': features['word_count'],
            'char_count': features['length'],
            'has_url': features['has_url'],
            'has_phone': features['has_phone'],
        }
    })


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """Predict multiple messages at once."""
    if not load_models():
        return jsonify({'error': 'Models not trained yet.'}), 503

    data = request.get_json()
    messages = data.get('messages', [])
    model_key = data.get('model', 'best')

    if not messages:
        return jsonify({'error': 'No messages provided'}), 400

    if model_key not in _models:
        model_key = 'best' if 'best' in _models else list(_models.keys())[0]

    model = _models[model_key]
    results = []

    for msg in messages[:50]:  # cap at 50
        clean = clean_text(msg)
        pred = model.predict([clean])[0]
        label = 'spam' if pred == 1 else 'ham'
        results.append({'message': msg, 'prediction': label, 'is_spam': bool(pred == 1)})

    spam_count = sum(1 for r in results if r['is_spam'])
    return jsonify({
        'results': results,
        'summary': {
            'total': len(results),
            'spam': spam_count,
            'ham': len(results) - spam_count
        }
    })


@app.route('/api/models', methods=['GET'])
def get_models():
    """Return model comparison results."""
    if not load_models():
        return jsonify({'error': 'Models not trained yet.'}), 503
    return jsonify(_results)


@app.route('/api/examples', methods=['GET'])
def get_examples():
    """Return example messages."""
    examples = {
        'spam': [
            "WINNER!! As a valued network customer you have been selected to receivea 900 prize reward! To claim call 09061701461.",
            "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121",
            "URGENT! Your Mobile number has been awarded a 2,000 Bonus Caller Prize on 5/9/03. Call 09066364589 to claim.",
            "Congratulations ur awarded 500 of CD vouchers or 125gift guaranteed & Free entry 2 competition sms code",
            "You have 1 new voicemail. Call 123 to listen. http://claim-prizes.com/free",
        ],
        'ham': [
            "Hey, are you coming to the meeting tomorrow at 10am?",
            "I'll be home late tonight. Don't wait up for dinner.",
            "Can you pick up some groceries on your way back? We need milk and eggs.",
            "Happy birthday! Hope your day is amazing. Let's celebrate this weekend.",
            "Just finished the report. Sending it over to you now.",
        ]
    }
    return jsonify(examples)


if __name__ == '__main__':
    print("\n🚀 Starting SMS Spam Classifier API...")
    print("📍 URL: http://localhost:5000")
    print("📊 API Docs: http://localhost:5000/api/status\n")

    loaded = load_models()
    if not loaded:
        print("⚠️  No trained models found.")
        print("👉  Run: python backend/train_model.py\n")
    else:
        print(f"✅ Models loaded: {list(_models.keys())}\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
