# ⚡ SpamSense — SMS Spam Classifier

A full-stack ML application that classifies SMS messages as spam or legitimate using
**TF-IDF** features with **Naive Bayes**, **Logistic Regression**, and **SVM** classifiers.

---

## 📁 Project Structure

```
sms-spam-classifier/
├── backend/
│   ├── app.py              # Flask REST API
│   └── train_model.py      # ML training pipeline
├── frontend/
│   ├── index.html          # Main UI
│   └── static/
│       ├── css/style.css   # Styles
│       └── js/app.js       # Frontend logic
├── models/                 # Saved model files (auto-created)
├── data/                   # Dataset (optional local copy)
├── run.py                  # One-command startup
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set up Kaggle credentials
If you want to auto-download the dataset from Kaggle:
```bash
# Install kaggle CLI, then place kaggle.json in ~/.kaggle/
pip install kaggle
```

Or manually download `spam.csv` from:
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
and place it in `data/spam.csv`.

### 3. Run everything with one command
```bash
python run.py
```

This will:
- Train all models (if not already trained)
- Start the Flask server at http://localhost:5000

### Or run steps separately:
```bash
# Train only
python backend/train_model.py

# Start server only (after training)
python backend/app.py
```

Open **http://localhost:5000** in your browser.

---

## 🧠 ML Pipeline

### Preprocessing
- Lowercase conversion
- URL normalization → `[url]`
- Number normalization → `[num]`
- Punctuation removal
- Stop-word removal (NLTK)
- Porter stemming

### Feature Extraction
**TF-IDF Vectorizer** with:
- 8,000 features
- Unigrams + bigrams (1,2)
- Sublinear TF scaling
- Document frequency filtering (min_df=2, max_df=0.95)

### Classifiers
| Model | Strengths |
|-------|-----------|
| **Naive Bayes** (MultinomialNB) | Fast, works well with text, handles small data |
| **Logistic Regression** | Probabilistic outputs, highly interpretable |
| **Linear SVM** | High accuracy, good with high-dimensional TF-IDF |

### Evaluation
- 80/20 train-test split (stratified)
- 5-fold cross-validation
- Metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/status` | Check if models are ready |
| POST | `/api/train` | Trigger model training |
| POST | `/api/predict` | Classify a single message |
| POST | `/api/predict/batch` | Classify multiple messages |
| GET | `/api/models` | Get model performance results |
| GET | `/api/examples` | Get example messages |

### Example: Classify a message
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"message": "WINNER!! You have won a 1000 prize!", "model": "best"}'
```

Response:
```json
{
  "prediction": "spam",
  "is_spam": true,
  "confidence": 99.2,
  "spam_probability": 99.2,
  "ham_probability": 0.8,
  "model_used": "svm",
  "processing_time_ms": 1.4,
  "indicators": [
    {"label": "Prize/money language", "risk": "high"},
    {"label": "Contains exclamation marks", "risk": "medium"}
  ]
}
```

---

## 📊 Expected Performance (on UCI SMS Spam Collection)

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Naive Bayes | ~97% | ~96% | ~93% | ~94% |
| Logistic Regression | ~98% | ~98% | ~95% | ~97% |
| **SVM** | **~98.5%** | **~99%** | **~96%** | **~97.5%** |

---

## 🖥️ UI Features
- **Classify Tab**: Real-time single message classification with confidence scores
- **Analytics Tab**: Interactive model comparison charts, confusion matrices, dataset stats
- **Batch Tab**: Classify up to 50 messages at once
- **Train Tab**: Trigger training from the browser with live log output
- **History**: Last 20 classifications saved locally

---

## 📦 Dataset

The [UCI SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) contains:
- **5,572** labeled SMS messages
- **4,825** legitimate (ham)
- **747** spam

---

## 🔧 Requirements

- Python 3.8+
- See `requirements.txt` for all dependencies
