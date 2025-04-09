import numpy as np
from collections import defaultdict

def match_news_to_market(
    lines,
    pre_interval=1.0,    # how many seconds BEFORE news to average for "pre" price
    post_start=0.1,      # earliest time AFTER news to begin "post" averaging
    post_end=1.0         # latest time AFTER news to end "post" averaging
):
    """
    Match each *unstructured* news event to the fair-value change of the corresponding
    stock by averaging mid-prices immediately before & after the news.

    Steps:
      1) Build an index of valid book data (skip any inverted quotes).
      2) For each news event, compute:
         - Pre-window [news_ts - pre_interval, news_ts)
         - Post-window (news_ts + post_start, news_ts + post_end)
      3) Take average mid-price in each window, then delta = post_avg - pre_avg.

    :param lines: list of dicts from your JSON log
    :param pre_interval: time in seconds before the news to average for the "pre" price
    :param post_start: earliest offset after news to start averaging for "post" price
    :param post_end: latest offset after news to end averaging
    :return: list of dicts [{'symbol':..., 'news':..., 'delta':...}, ...]
    """
    matched_data = []

    # We'll log to 'diagnostics_log.txt' for debugging
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write("\n=== match_news_to_market START ===\n")
        diag_log.write(
            f"Using pre_interval={pre_interval}, post_start={post_start}, post_end={post_end}\n"
        )

    # 1) Build index of book data (symbol → list of valid book updates)
    symbol_to_books = defaultdict(list)
    for entry in lines:
        if entry.get('type') == 'book':
            bid = entry.get('best_bid_px')
            ask = entry.get('best_ask_px')
            # Skip if data is missing or inverted (ask < bid)
            if bid is not None and ask is not None and ask >= bid:
                symbol = entry['symbol']
                symbol_to_books[symbol].append(entry)

    # Sort each symbol's book list by timestamp
    for sym in symbol_to_books:
        symbol_to_books[sym].sort(key=lambda x: x['timestamp_local'])

    def get_mid(book):
        return (book['best_bid_px'] + book['best_ask_px']) / 2

    # 2) Go through each news event
    for entry in lines:
        if entry.get('type') != 'news':
            continue
        # We only train on unstructured text news
        if entry['news'].get('kind') != 'unstructured':
            continue

        # Grab the raw text
        content = entry['news']['new_data'].get('content')
        if not content:
            continue

        news_ts = entry['timestamp_local']

        # Define the pre-window and post-window
        pre_window_start = news_ts - pre_interval  # T - 1.0
        pre_window_end   = news_ts                # up to T
        post_window_start = news_ts + post_start  # T + 0.1
        post_window_end   = news_ts + post_end    # T + 1.0

        # 3) For each symbol, find pre-window & post-window mid-prices
        for symbol, books in symbol_to_books.items():
            # Books in [pre_window_start, pre_window_end)
            pre_books = [
                b for b in books
                if pre_window_start <= b['timestamp_local'] < pre_window_end
            ]
            # Books in (post_window_start, post_window_end)
            post_books = [
                b for b in books
                if post_window_start <= b['timestamp_local'] < post_window_end
            ]

            if not pre_books or not post_books:
                # Optional logging of no match
                continue

            # Compute average mid in each window
            pre_mids = [get_mid(b) for b in pre_books]
            post_mids = [get_mid(b) for b in post_books]
            if not pre_mids or not post_mids:
                continue  # shouldn't happen, but just to be safe

            pre_avg = np.mean(pre_mids)
            post_avg = np.mean(post_mids)
            delta = post_avg - pre_avg

            matched_data.append({
                'symbol': symbol,
                'news': content,
                'delta': delta
            })

    # Final summary logging
    with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
        diag_log.write(f"Total matched data points: {len(matched_data)}\n")
        diag_log.write("=== match_news_to_market END ===\n\n")

    return matched_data
