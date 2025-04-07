import json
from .vectorizer import BertVectorizer
from .estimator import FairDeltaRegressor
from .match import match_news_to_market
from collections import defaultdict

def prepare_training_data(filepath):
    # We'll log to 'diagnostics_log.txt' for debugging
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("\n=== prepare_training_data START ===\n")
        diag_log.write(f"Reading file: {filepath}\n")

    # Load JSONL file
    with open(filepath, "r") as f:
        lines = [json.loads(line) for line in f]

    # Match news events with subsequent fair value changes
    matched_data = match_news_to_market(lines)

    # Organize training data per stock
    stock_to_examples = defaultdict(list)
    for item in matched_data:
        symbol = item['symbol']
        news = item['news']
        delta = item['delta']  # Fair value change
        stock_to_examples[symbol].append((news, delta))

    # Cause #1 and #2 logging: check how many samples for each symbol and range of deltas
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("=== Matching Summary ===\n")
        for sym, examples in stock_to_examples.items():
            deltas = [d for (_, d) in examples]
            diag_log.write(f"Symbol: {sym}, #Samples: {len(examples)}\n")
            if deltas:
                diag_log.write(f"   Delta range: [{min(deltas):.2f}, {max(deltas):.2f}]\n")

        diag_log.write("=== prepare_training_data END ===\n\n")

    return stock_to_examples


def train_model_for_each_stock(stock_training_data):
    models = {}
    vectorizer = BertVectorizer()

    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("=== train_model_for_each_stock START ===\n")

    for stock, examples in stock_training_data.items():
        texts = [text for text, _ in examples]
        deltas = [delta for _, delta in examples]

        # If not enough variance, skip
        if len(set(deltas)) < 2:
            with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
                diag_log.write(f"Skipping {stock} because deltas have too little variance.\n")
            continue

        # Vectorize
        X = vectorizer.vectorize(texts).numpy()

        # Cause #3 logging: shape of X and y
        with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
            diag_log.write(f"Stock: {stock}, X.shape={X.shape}, #deltas={len(deltas)}\n")

        model = FairDeltaRegressor()
        model.fit(X, deltas, stock)
        models[stock] = model

    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("=== train_model_for_each_stock END ===\n\n")

    return models
