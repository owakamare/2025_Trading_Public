import os
import joblib
import numpy as np
from .vectorizer import BertVectorizer
from .estimator import FairDeltaRegressor  # not from .estimator

class NewsFairEstimator:
    def __init__(self, model_dir="models"):
        self.vectorizer = BertVectorizer()
        self.models = {}
        self.last_prediction = {}

        # Load all models from model_dir
        for filename in os.listdir(model_dir):
            if filename.endswith("_model.pkl"):
                symbol = filename.replace("_model.pkl", "")
                self.models[symbol] = joblib.load(os.path.join(model_dir, filename))

    def update(self, content: str):
        if not content:
            return []

        vector = self.vectorizer.vectorize([content])[0].numpy()

        updated_symbols = []

        for symbol, model in self.models.items():
            pred = model.predict_single(vector, symbol)
            self.last_prediction[symbol] = pred
            updated_symbols.append(symbol)

        return updated_symbols

    def get(self, symbol):
        return self.last_prediction.get(symbol, 0.0)
