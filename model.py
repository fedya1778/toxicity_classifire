import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASELINE_MODEL_PATH = "models/baseline_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
BERT_MODEL_DIR = "models/bert_model"


class BaselineClassifier:
    def __init__(self):
        self.model = joblib.load(BASELINE_MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)

    def predict(self, text: str):
        vec = self.vectorizer.transform([text])
        pred = self.model.predict(vec)[0]
        proba = self.model.predict_proba(vec)[0]
        confidence = proba[pred]
        label = "toxic" if pred == 1 else "not toxic"
        return label, float(confidence)


class BertClassifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str):
        inputs = self.tokenizer(
            text, truncation=True, padding="max_length", max_length=128, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=1)[0]
        pred = torch.argmax(probs).item()
        confidence = probs[pred].item()
        label = "toxic" if pred == 1 else "not toxic"
        return label, confidence