import numpy as np
from collections import defaultdict

def convert_to_seconds(ts):
    """
    Convert a timestamp (float or string) to seconds.
    If timestamp is >1e10, assume milliseconds -> convert to seconds.
    """
    try:
        t = float(ts)
    except (ValueError, TypeError):
        return None
    if t > 1e10:
        return t / 1000.0
    return t

def match_news_to_market(
    lines,
    pre_interval=0.5,  # seconds before news to average pre-news price
    post_end=1.0,      # window after news
    min_pre_books=1,
    min_post_books=1
):
    """
    For each unstructured news event, compute a fair-value delta by:
      - pre-window [news_ts - pre_interval, news_ts)
      - post-window [news_ts, news_ts + post_end)

    BUT if the news item has no 'symbol' or "GLOBAL", we attempt to match
    it with *every* symbol in symbol_to_books, effectively saying: "All
    stocks are impacted by this news."

    Returns a list of dicts:
       {
         'symbol': <ticker>,
         'news_text': <the content>,
         'news_subtype': <the unstructured type>,
         'delta': <float>
       }
    """

    matched_data = []
    symbol_to_books = defaultdict(list)

    ####################################################################
    # 1) Collect / sort all book data by symbol
    ####################################################################
    for entry in lines:
        if entry.get("type") == "book":
            bid = entry.get("best_bid_px")
            ask = entry.get("best_ask_px")
            if bid is not None and ask is not None and ask >= bid:
                symbol = entry.get("symbol")
                t = convert_to_seconds(entry.get("timestamp_local"))
                if symbol is not None and t is not None:
                    entry["timestamp_local"] = t
                    symbol_to_books[symbol].append(entry)

    # Sort by time
    for symbol in symbol_to_books:
        symbol_to_books[symbol].sort(key=lambda x: x["timestamp_local"])

    def get_mid(book):
        bid = book.get("best_bid_px")
        ask = book.get("best_ask_px")
        bids = book.get("bids", {})
        asks = book.get("asks", {})
        bid_vol = bids.get(str(bid), 1) if bids else 1
        ask_vol = asks.get(str(ask), 1) if asks else 1
        total_vol = bid_vol + ask_vol
        if total_vol > 0:
            return (bid * bid_vol + ask * ask_vol) / total_vol
        else:
            return (bid + ask) / 2

    ####################################################################
    # 2) For each unstructured news event, compute delta for each symbol
    ####################################################################
    for entry in lines:
        if entry.get("type") != "news":
            continue
        raw = entry.get("raw", {})
        if raw.get("kind") != "unstructured":
            continue

        # Extract the text and type
        content = raw.get("new_data", {}).get("content", "")
        unstr_type = raw.get("new_data", {}).get("type", "unknown")
        if not content:
            continue

        news_ts = convert_to_seconds(entry.get("timestamp_local"))
        if news_ts is None:
            continue

        # If no symbol or 'GLOBAL', we treat as relevant to ALL symbols
        # otherwise, we treat as relevant to the given stock only
        news_ticker = entry.get("symbol", "GLOBAL")
        if news_ticker == "GLOBAL":
            candidate_symbols = list(symbol_to_books.keys())
        else:
            candidate_symbols = [news_ticker]

        # For each candidate symbol, see if we can get a pre/post average
        for sym in candidate_symbols:
            books = symbol_to_books.get(sym, [])
            if not books:
                continue

            # Pre-window
            pre_start = news_ts - pre_interval
            pre_end = news_ts
            pre_books = [b for b in books if pre_start <= b["timestamp_local"] < pre_end]
            if len(pre_books) < min_pre_books:
                # Not enough data for pre-window -> skip this symbol
                continue
            pre_avg = np.mean([get_mid(b) for b in pre_books])

            # Post-window
            post_start_time = news_ts
            post_end_time = news_ts + post_end
            post_books = [b for b in books if post_start_time <= b["timestamp_local"] < post_end_time]
            if len(post_books) < min_post_books:
                # Not enough data for post-window -> skip this symbol
                continue
            post_avg = np.mean([get_mid(b) for b in post_books])

            delta = post_avg - pre_avg

            matched_data.append({
                "symbol": sym,
                "news_text": content,
                "news_subtype": unstr_type,
                "delta": delta
            })

    ####################################################################
    # 3) Logging
    ####################################################################
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        msg = f"[match.py] match_news_to_market matched {len(matched_data)} data points.\n"
        print(msg)  # console
        diag_log.write(msg)
        diag_log.flush()

    return matched_data
