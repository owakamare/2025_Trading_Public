import os
import joblib
import numpy as np
from .vectorizer import BertVectorizer
from .estimator import FairDeltaRegressor

class NewsFairEstimator:
    def __init__(self, model_dir="models"):
        self.vectorizer = BertVectorizer()
        self.models = {}
        self.last_prediction = {}

        # Load all models from model_dir.
        # Model filenames follow the pattern: STOCK_UNSTR.pkl, e.g., "MKJ_Exchange Alert_model.pkl".
        for filename in os.listdir(model_dir):
            if filename.endswith("_model.pkl"):
                # Example filename: "MKJ_Exchange Alert_model.pkl"
                # Remove the "_model.pkl" part:
                base = filename.replace("_model.pkl", "")
                # The base might be "MKJ_Exchange Alert" if that was your naming.
                # We’ll separate them by last underscore or something consistent:
                # Because unstructured_type can also have spaces, we must decide on a safe delimiter.
                # Let’s do a double underscore:  "MKJ__Exchange Alert_model.pkl"
                # But for simpler code, let's just do the first '_' as a split:
                # We'll store models in the folder as stock + 2 underscores + unstr_type.
                # e.g. "MKJ__Exchange Alert_model.pkl"
                # Then base is "MKJ__Exchange Alert".
                # We'll split on the double underscore:
                if "__" in base:
                    stock, unstr_type = base.split("__", 1)
                else:
                    # fallback if there's only one underscore
                    stock, unstr_type = base, "generic"
                model_path = os.path.join(model_dir, filename)
                self.models[(stock, unstr_type)] = joblib.load(model_path)

    def update(self, news_obj):
        """
        news_obj is a dictionary for an incoming news event.
        Example structure:
        {
            "type": "news",
            "raw": {
                "kind": "unstructured",
                "new_data": {
                    "content": "...",
                    "type": "Exchange Alert"
                }
            },
            "symbol": "MKJ",
            "timestamp_local": 1744422615.7491643,
            ...
        }
        """
        # If not a "news" type, skip
        if news_obj.get("type") != "news":
            return []

        # If the raw doesn't exist or isn't unstructured, skip
        raw = news_obj.get("raw", {})
        if raw.get("kind") != "unstructured":
            return []

        content = raw.get("new_data", {}).get("content")
        unstructured_type = raw.get("new_data", {}).get("type", "unknown")
        if not content:
            return []

        # Which symbol do we attach this to? If missing, default "GLOBAL".
        symbol = news_obj.get("symbol", "GLOBAL")

        # Vectorize
        vector = self.vectorizer.vectorize([content])[0].numpy()

        # Attempt to find a model for (symbol, unstructured_type).
        # If no exact match, we can skip or use a fallback. We'll skip if we do not have a model.
        model_key = (symbol, unstructured_type)
        fallback_key = (symbol, "unknown")

        updated_symbols = []
        if model_key in self.models:
            pred = self.models[model_key].predict_single(vector, symbol)
            confidence = float(min(1.0, abs(pred) / 10))
            self.last_prediction[symbol] = (pred, confidence)
            updated_symbols.append(symbol)
        elif fallback_key in self.models:
            pred = self.models[fallback_key].predict_single(vector, symbol)
            confidence = float(min(1.0, abs(pred) / 10))
            self.last_prediction[symbol] = (pred, confidence)
            updated_symbols.append(symbol)
        else:
            # If there's truly no model for that combination, we do nothing. 
            # You could add a default of 0,0 if you want:
            self.last_prediction[symbol] = (0.0, 0.0)
            # not adding symbol to updated_symbols means "no new update" from the perspective of the user.

        return updated_symbols

    def get(self, symbol):
        """
        Retrieve the last prediction for a given symbol, or (0.0, 0.0) if none.
        """
        return self.last_prediction.get(symbol, (0.0, 0.0))
