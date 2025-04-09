import os
import json
import statistics
from collections import defaultdict

INTERVALS = [1, 3, 5, 7, 10, 20, 30, 60, 90]  # seconds
BASE_DIR = r"C:\Users\natha\Downloads\uchicago-trading-competition"
LOG_FILES = ["full_market_log_2.jsonl"]
OUTPUT_FILE = os.path.join(BASE_DIR, "analyze_market_logs", "concise_market_analysis_output.txt")

def parse_logs(filepaths):
    news_events = []
    stock_data = defaultdict(list)
    seen_headlines = defaultdict(int)

    for filepath in filepaths:
        with open(filepath, "r") as file:
            for line in file:
                try:
                    entry = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue

                if entry.get("type") == "news" and entry.get("news", {}).get("kind") == "unstructured":
                    content = entry["news"]["new_data"]["content"]
                    count = seen_headlines[content]
                    tag = f"{content}" if count == 0 else f"{content}-{count}"
                    seen_headlines[content] += 1
                    news_events.append({
                        "timestamp_local": entry["timestamp_local"],
                        "headline": tag
                    })

                elif entry.get("type") == "book":
                    if "best_bid_px" in entry and "best_ask_px" in entry:
                        if entry["best_bid_px"] is not None and entry["best_ask_px"] is not None:
                            stock_data[entry["symbol"]].append(entry)

    return news_events, stock_data

def analyze_movements(news_events, stock_data):
    results = defaultdict(lambda: defaultdict(dict))

    for symbol, entries in stock_data.items():
        entries.sort(key=lambda x: x["timestamp_local"])
        for news in news_events:
            news_time = news["timestamp_local"]
            headline = news["headline"]

            base_entry = next((e for e in entries if e["timestamp_local"] < news_time), None)
            if not base_entry:
                continue

            base_bid = base_entry["best_bid_px"]
            base_ask = base_entry["best_ask_px"]
            base_mid = (base_bid + base_ask) / 2
            results[symbol][headline]["intervals"] = {}

            for interval in INTERVALS:
                target_time = news_time + interval
                future_entry = next((e for e in entries if e["timestamp_local"] >= target_time), None)
                if not future_entry:
                    continue

                future_bid = future_entry["best_bid_px"]
                future_ask = future_entry["best_ask_px"]
                future_mid = (future_bid + future_ask) / 2
                change_pct = (future_mid - base_mid) / base_mid * 100
                results[symbol][headline]["intervals"][interval] = round(change_pct, 2)

    return results

def write_concise_output(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for symbol, headlines in results.items():
            f.write(f"{symbol}:\n")
            interval_changes = defaultdict(list)
            max_impact_intervals = []

            for headline, data in headlines.items():
                line = f'  "{headline[:40]}...":'
                intervals = data["intervals"]
                for interval in INTERVALS:
                    if interval in intervals:
                        pct = intervals[interval]
                        line += f" {interval}s:{pct:+.2f}%"
                        interval_changes[interval].append(pct)
                if intervals:
                    max_int = max(intervals.items(), key=lambda x: abs(x[1]))[0]
                    max_impact_intervals.append(max_int)
                f.write(line + "\n")

            # Summary stats
            f.write("\n  --- Summary ---\n")

            f.write("  Volatility (std dev % change):\n")
            for interval in INTERVALS:
                changes = interval_changes[interval]
                if len(changes) >= 2:
                    stddev = statistics.stdev(changes)
                    f.write(f"    {interval}s: {stddev:.2f}%\n")

            f.write("  Directional Consistency (%% positive):\n")
            for interval in INTERVALS:
                changes = interval_changes[interval]
                if changes:
                    pct_up = 100 * sum(1 for c in changes if c > 0) / len(changes)
                    f.write(f"    {interval}s: {pct_up:.1f}%\n")

            if max_impact_intervals:
                avg_max_impact = round(sum(max_impact_intervals) / len(max_impact_intervals), 2)
                f.write(f"  Avg Max Impact Interval: {avg_max_impact}s\n")

            f.write("\n")

def main():
    filepaths = [os.path.join(BASE_DIR, fname) for fname in LOG_FILES]
    news_events, stock_data = parse_logs(filepaths)
    results = analyze_movements(news_events, stock_data)
    write_concise_output(results)
    print(f"✅ Concise analysis written to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
