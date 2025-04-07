import json
import time
import numpy as np
from news_estimator import NewsFairEstimator

def backtest(filepath: str, pre_interval=1.0, post_start=0.1, post_end=1.0):
    estimator = NewsFairEstimator(model_dir="models")
    price_log = {}

    with open(filepath, "r") as f:
        lines = [json.loads(line.strip()) for line in f]

    # Cache book events by symbol for delta computation
    for obj in lines:
        if obj["type"] == "book":
            symbol = obj["symbol"]
            ts = obj["timestamp_local"]
            bid = obj.get("best_bid_px")
            ask = obj.get("best_ask_px")
            if bid is None or ask is None or ask < bid:
                continue
            mid = (bid + ask) / 2
            price_log.setdefault(symbol, []).append((ts, mid))

    print("Evaluating predictions...\n")

    for obj in lines:
        if obj["type"] != "news" or obj["news"]["kind"] != "unstructured":
            continue

        content = obj["news"]["new_data"].get("content")
        if not content:
            continue

        news_ts = obj["timestamp_local"]
        symbols = estimator.update(obj)
        for symbol in symbols:
            series = price_log.get(symbol, [])
            if not series:
                continue

            # Pre-window: [news_ts - pre_interval, news_ts)
            pre_prices = [mid for ts, mid in series if news_ts - pre_interval <= ts < news_ts]
            # Post-window: (news_ts + post_start, news_ts + post_end)
            post_prices = [mid for ts, mid in series if news_ts + post_start < ts < news_ts + post_end]

            if not pre_prices or not post_prices:
                continue

            delta_true = np.mean(post_prices) - np.mean(pre_prices)
            delta_pred, conf = estimator.get(symbol)

            print(f"Symbol: {symbol}, ΔTrue: {delta_true:.2f}, ΔPred: {delta_pred:.2f}, Conf: {conf:.2f}")

if __name__ == "__main__":
    backtest("C:/Users/natha/Downloads/uchicago-trading-competition/full_market_log_1.jsonl")
