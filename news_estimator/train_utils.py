import json
from collections import defaultdict
from tqdm import tqdm

from .match import match_news_to_market
from .vectorizer import BertVectorizer
from .estimator import FairDeltaRegressor

def prepare_training_data(filepath):
    """
    Parses the JSONL file at `filepath` and pairs each unstructured news event
    with its subsequent fair-value delta. Returns a nested dict:
       { stock: { unstr_type: [(news_text, delta), ...], ...}, ... }
    """
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("\n=== prepare_training_data START ===\n")
        diag_log.write(f"[train_utils.py] Preparing training data for file: {filepath}\n")
        diag_log.flush()

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [json.loads(line.strip()) for line in f]

    matched_data = match_news_to_market(lines)
    # matched_data is a list of dicts:
    #   { "symbol": ..., "news_text": ..., "news_subtype": ..., "delta": ... }

    # We'll group them in a nested dict:
    #   stock_to_examples[symbol][unstructured_type] -> list of (text, delta)
    stock_to_examples = defaultdict(lambda: defaultdict(list))

    for item in matched_data:
        symbol = item["symbol"]
        text = item["news_text"]
        unstr_type = item["news_subtype"]
        delta = item["delta"]
        stock_to_examples[symbol][unstr_type].append((text, delta))

    # Log some stats
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        for sym, subtype_dict in stock_to_examples.items():
            for untype, examples in subtype_dict.items():
                deltas = [d for (_, d) in examples]
                diag_log.write(f"[train_utils.py] Symbol={sym}, UnstrType={untype}, #Samples={len(examples)}\n")
                if deltas:
                    diag_log.write(f"    Delta range: [{min(deltas):.2f}, {max(deltas):.2f}]\n")
        diag_log.write("=== prepare_training_data END ===\n\n")
        diag_log.flush()

    return stock_to_examples

def prepare_training_data_from_files(file_paths):
    """
    Reads multiple JSONL files listed in file_paths and combines the training examples
    from each file into a single nested dict:
      { stock: { unstr_type: [(news_text, delta), ...] } }
    """
    combined_data = defaultdict(lambda: defaultdict(list))

    for fp in file_paths:
        data = prepare_training_data(fp)
        for stock, sub_dict in data.items():
            for untype, examples in sub_dict.items():
                combined_data[stock][untype].extend(examples)

    return combined_data

def train_model_for_each_stock(stock_training_data):
    """
    Trains a FairDeltaRegressor model for each (stock, unstr_type) pair.
    Returns a dict keyed by (stock, unstr_type).
    """
    models = {}
    vectorizer = BertVectorizer()

    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("=== train_model_for_each_stock START ===\n")
        diag_log.flush()

    for stock, untype_dict in stock_training_data.items():
        for untype, examples in untype_dict.items():
            texts = [text for (text, _) in examples]
            deltas = [delta for (_, delta) in examples]

            # Need at least 2 unique delta values to do any real training
            if len(set(deltas)) < 2:
                with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
                    diag_log.write(f"[train_utils.py] Skipping {stock}/{untype} due to too little variance.\n")
                    diag_log.flush()
                continue

            # Vectorize
            X = vectorizer.vectorize(texts).numpy()

            with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
                diag_log.write(f"[train_utils.py] Training on {stock}/{untype}, X.shape={X.shape}, #deltas={len(deltas)}\n")
                diag_log.flush()

            model = FairDeltaRegressor()
            model.fit(X, deltas, stock)
            models[(stock, untype)] = model

    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("=== train_model_for_each_stock END ===\n\n")
        diag_log.flush()

    return models
