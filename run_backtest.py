import json
import numpy as np
import matplotlib.pyplot as plt

from news_estimator import NewsFairEstimator

##############################################################################
# 1) Utility Function: get_mid(book)
##############################################################################
def get_mid(book):
    bid = book.get('best_bid_px')
    ask = book.get('best_ask_px')
    if bid is None or ask is None:
        return None
    bids = book.get('bids', {})
    asks = book.get('asks', {})
    bid_vol = bids.get(str(bid), 1) if bids else 1
    ask_vol = asks.get(str(ask), 1) if asks else 1
    total_vol = bid_vol + ask_vol
    if total_vol > 0:
        return (bid * bid_vol + ask * ask_vol) / total_vol
    else:
        return (bid + ask) / 2

##############################################################################
# 2) Plotting function
##############################################################################
def plot_metrics(true_vals, pred_vals, filename_prefix):
    true_arr = np.array(true_vals)
    pred_arr = np.array(pred_vals)
    mae = np.mean(np.abs(pred_arr - true_arr))
    rmse = np.sqrt(np.mean((pred_arr - true_arr) ** 2))

    if len(set(true_arr)) > 1:
        r2 = 1 - np.sum((true_arr - pred_arr)**2) / np.sum((true_arr - np.mean(true_arr))**2)
        corr = np.corrcoef(true_arr, pred_arr)[0, 1]
    else:
        r2 = 0.0
        corr = 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: True vs. Pred
    ax = axes[0]
    ax.scatter(true_arr, pred_arr, alpha=0.7)
    min_val = min(np.min(true_arr), np.min(pred_arr))
    max_val = max(np.max(true_arr), np.max(pred_arr))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal')
    ax.set_xlabel("True Delta")
    ax.set_ylabel("Predicted Delta")
    ax.set_title("True vs Predicted Delta")
    ax.legend()
    ax.text(0.05, 0.95,
            f"MAE: {mae:.2f}\nRMSE: {rmse:.2f}\nR²: {r2:.2f}\nCorr: {corr:.2f}",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top')

    # Right: Residual distribution
    ax2 = axes[1]
    residuals = pred_arr - true_arr
    ax2.hist(residuals, bins=20, edgecolor='black', alpha=0.7)
    ax2.set_xlabel("Residuals (Predicted - True)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Histogram of Residuals")

    plt.tight_layout()
    out_file = f"{filename_prefix}_metrics.png"
    plt.savefig(out_file)
    print(f"[backtest] Saved metrics plot as {out_file}")
    plt.close(fig)

##############################################################################
# 3) The main backtest function
##############################################################################
def backtest(filepath: str, pre_interval=0.5, post_end=1.0):
    """
    Evaluate the NewsFairEstimator predictions vs. the "true" mid-price delta.

    1) If a news line has a symbol, only test that one stock.
       If it is missing or "GLOBAL", test all 5: ["APT", "DLR", "MKJ", "AKAV", "AKIM"].

    2) For each news event, we:
       - Force the model to update using (symbol, unstr_type).
       - Compute the "true" delta from pre/post windows.
       - Retrieve the predicted delta from the estimator.
    """
    # 3.1) Our "universe" of 5 symbols
    ALL_SYMBOLS = ["APT", "DLR", "MKJ", "AKAV", "AKIM"]

    # 3.2) Instantiate the estimator
    estimator = NewsFairEstimator(model_dir="models")

    # 3.3) Read the JSONL file
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [json.loads(line.strip()) for line in f]

    # 3.4) Create a price log for each symbol
    price_log = {}
    for obj in lines:
        if obj.get("type") == "book":
            symbol = obj.get("symbol")
            ts = obj.get("timestamp_local")
            if symbol is not None and ts is not None:
                price_log.setdefault(symbol, []).append(obj)

    # sort each symbol's list by time
    for symbol in price_log:
        price_log[symbol].sort(key=lambda x: x.get("timestamp_local", 0))

    print(f"[backtest] Evaluating predictions for file: {filepath}")
    true_values = []
    pred_values = []

    ############################################################################
    # 3.5) Loop through lines, find unstructured news. Apply to all relevant syms
    ############################################################################
    for obj in lines:
        if obj.get("type") != "news":
            continue
        raw = obj.get("raw", {})
        if raw.get("kind") != "unstructured":
            continue

        # Extract text
        content = raw.get("new_data", {}).get("content", "")
        if not content:
            continue

        news_ts = obj.get("timestamp_local")
        if news_ts is None:
            continue

        # Symbol from the feed
        feed_symbol = obj.get("symbol", "GLOBAL")
        if feed_symbol in [None, "GLOBAL"]:
            candidate_symbols = ALL_SYMBOLS
        else:
            candidate_symbols = [feed_symbol]

        # 3.6) For each candidate symbol:
        for symbol in candidate_symbols:
            # We'll temporarily "override" symbol in the news object
            # so that NewsFairEstimator.update() picks the correct (symbol, unstr_type) model.
            # E.g. ("APT", "Exchange Alert")
            temp_obj = dict(obj)  # shallow copy
            temp_obj["symbol"] = symbol

            # 1) Let the estimator update itself
            updated_syms = estimator.update(temp_obj)

            # If this (symbol, unstr_type) didn't match any model, updated_syms = []
            # We'll still measure a delta from price data if available.

            # 2) Grab that symbol's book updates
            books = price_log.get(symbol, [])
            if not books:
                continue

            # pre-window
            pre_start = news_ts - pre_interval
            pre_end = news_ts
            pre_books = [
                b for b in books
                if pre_start <= b.get("timestamp_local", 0) < pre_end
            ]
            pre_mids = [m for m in (get_mid(b) for b in pre_books) if m is not None]
            if len(pre_mids) < 2:
                continue
            pre_avg = np.mean(pre_mids)

            # post-window
            post_start = news_ts
            post_end_time = news_ts + post_end
            post_books = [
                b for b in books
                if post_start <= b.get("timestamp_local", 0) < post_end_time
            ]
            post_mids = [m for m in (get_mid(b) for b in post_books) if m is not None]
            if len(post_mids) < 2:
                continue
            post_avg = np.mean(post_mids)

            # 3) The "true" delta
            delta_true = post_avg - pre_avg

            # 4) The "predicted" delta from the estimator
            delta_pred, conf = estimator.get(symbol)

            # If updated_syms was empty, delta_pred might just be (0,0).
            # If updated_syms included this symbol, we get a real model's prediction.

            msg = (f"[backtest] Symbol={symbol}, "
                   f"ΔTrue={delta_true:.4f}, ΔPred={delta_pred:.4f}, "
                   f"Conf={conf:.2f}")
            print(msg)

            true_values.append(delta_true)
            pred_values.append(delta_pred)

    ############################################################################
    # 3.7) If we got any predictions, do a metrics plot
    ############################################################################
    if true_values and pred_values:
        import os
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        plot_metrics(true_values, pred_values, filename_prefix=f"backtest_{base_name}")
    else:
        print("[backtest] No valid predictions to compute metrics and plots.")

##############################################################################
# 4) Main script entry point
##############################################################################
if __name__ == "__main__":
    file_paths = [
        r"C:\Users\natha\Downloads\uchicago-trading-competition\full_market_log_1.jsonl",
    ]
    for path in file_paths:
        print("---------------------------------------------------------")
        backtest(path, pre_interval=0.5, post_end=1.0)
