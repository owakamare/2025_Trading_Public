# init.py
import json
from tqdm import tqdm

def parse_log_file(file_path, window=10):
    """
    Parses the log and pairs each unstructured news item with fair value deltas per stock
    """
    logs = []
    with open(file_path, 'r') as f:
        for line in f:
            logs.append(json.loads(line))

    news_data = []
    fair_values = {}  # stock → list of (timestamp, mid_price)
    deltas = []

    for entry in tqdm(logs):
        if entry["type"] == "book":
            symbol = entry["symbol"]
            mid = (entry["best_bid_px"] + entry["best_ask_px"]) / 2
            fair_values.setdefault(symbol, []).append((entry["timestamp_local"], mid))
        elif entry["type"] == "news" and entry["news"]["kind"] == "unstructured":
            headline = entry["news"]["new_data"]["content"]
            news_time = entry["timestamp_local"]

            for symbol, prices in fair_values.items():
                # Get the closest price before and after the news
                pre = [p for t, p in prices if t < news_time]
                post = [p for t, p in prices if news_time <= t < news_time + window]

                if pre and post:
                    delta = post[-1] - pre[-1]
                    news_data.append((symbol, headline, delta))

    return news_data  # list of (symbol, headline, delta)
