import os
import json
import statistics
from collections import defaultdict

INTERVALS = [1, 3, 5, 7, 10, 15, 20, 30, 60]  # seconds
BASE_DIR = "C:\\Users\\natha\\Downloads\\uchicago-trading-competition"
LOG_FILES = ["full_market_log.jsonl"]
OUTPUT_FILE = "market_analysis_output.txt"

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

def analyze_post_news_movements(news_events, stock_data):
    results = defaultdict(lambda: defaultdict(dict))

    for symbol, entries in stock_data.items():
        entries.sort(key=lambda x: x["timestamp_local"])
        for news in news_events:
            news_time = news["timestamp_local"]
            headline = news["headline"]

            base_entry = next((e for e in entries if e["timestamp_local"] < news_time), None)
            if not base_entry:
                continue

            base_bid = base_entry.get("best_bid_px")
            base_ask = base_entry.get("best_ask_px")
            if base_bid is None or base_ask is None:
                continue

            base_mid = (base_bid + base_ask) / 2
            results[symbol][headline]["base"] = base_mid
            results[symbol][headline]["intervals"] = {}

            for interval in INTERVALS:
                target_time = news_time + interval
                future_entry = next((e for e in entries if e["timestamp_local"] >= target_time), None)
                if not future_entry:
                    continue

                future_bid = future_entry.get("best_bid_px")
                future_ask = future_entry.get("best_ask_px")
                if future_bid is None or future_ask is None:
                    continue

                future_mid = (future_bid + future_ask) / 2
                pct_change = (future_mid - base_mid) / base_mid * 100
                results[symbol][headline]["intervals"][interval] = {
                    "after": round(future_mid, 4),
                    "change_pct": round(pct_change, 4)
                }

    return results

def print_results(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for symbol, headlines in results.items():
            f.write(f"\n=== {symbol} ===\n")
            all_changes_by_interval = defaultdict(list)

            for headline, data in headlines.items():
                f.write(f"\nHeadline: {headline}\n")
                f.write(f"Before: {round(data['base'], 4)}\n")
                for interval in sorted(data["intervals"].keys()):
                    after = data["intervals"][interval]["after"]
                    change_pct = data["intervals"][interval]["change_pct"]
                    f.write(f"{interval}s After -> After: {after}, Change: {change_pct:+.4f}%\n")
                    all_changes_by_interval[interval].append(change_pct)

            # --- Advanced Stats ---
            f.write(f"\n--- Summary Stats for {symbol} ---\n")

            # 1. Volatility
            f.write("Volatility (Std Dev of % Change per Interval):\n")
            for interval in INTERVALS:
                changes = all_changes_by_interval[interval]
                if len(changes) >= 2:
                    stddev = statistics.stdev(changes)
                    f.write(f"  {interval}s: {stddev:.4f}%\n")
                else:
                    f.write(f"  {interval}s: N/A\n")

            # 2. Directional Consistency
            f.write("\nDirectional Consistency (% of intervals that increased):\n")
            for interval in INTERVALS:
                changes = all_changes_by_interval[interval]
                if changes:
                    up_count = sum(1 for c in changes if c > 0)
                    pct_up = (up_count / len(changes)) * 100
                    f.write(f"  {interval}s: {pct_up:.2f}%\n")
                else:
                    f.write(f"  {interval}s: N/A\n")

            # 3. Time to Max Impact
            f.write("\nTime to Max Impact (avg interval where max change occurs):\n")
            max_impact_times = []
            for headline, data in headlines.items():
                intervals = data["intervals"]
                if intervals:
                    max_interval = max(intervals.items(), key=lambda x: abs(x[1]["change_pct"]))[0]
                    max_impact_times.append(max_interval)
            if max_impact_times:
                avg_max_time = round(sum(max_impact_times) / len(max_impact_times), 2)
                f.write(f"  Avg: {avg_max_time}s\n")
            else:
                f.write("  N/A\n")

            # 4. Overall Aggregated Impact
            f.write("\nOverall Aggregated Impact:\n")
            for interval in INTERVALS:
                changes = all_changes_by_interval[interval]
                if changes:
                    mean = statistics.mean(changes)
                    median = statistics.median(changes)
                    f.write(f"  {interval}s -> Mean: {mean:+.4f}%, Median: {median:+.4f}%\n")
                else:
                    f.write(f"  {interval}s -> N/A\n")

            # 5. Reversion vs Momentum
            f.write("\nReversion vs Momentum:\n")
            for headline, data in headlines.items():
                intervals = sorted(data["intervals"].keys())
                changes = [data["intervals"][i]["change_pct"] for i in intervals]
                if len(changes) >= 2:
                    trend = "↑ Momentum" if changes[-1] > changes[0] else "↓ Reversion"
                    f.write(f"  {headline}: {trend}\n")
                else:
                    f.write(f"  {headline}: N/A\n")

def main():
    filepaths = [os.path.join(BASE_DIR, fname) for fname in LOG_FILES]
    news_events, stock_data = parse_logs(filepaths)
    results = analyze_post_news_movements(news_events, stock_data)
    print_results(results)
    print(f"Analysis complete. Results written to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
