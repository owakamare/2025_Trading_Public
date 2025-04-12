import asyncio
import json
import time
import hashlib
import os
import re
from typing import Optional
from utcxchangelib import xchange_client
from fair_manager import FairManager

SYMBOLS = ['APT', 'DLR', 'MKJ', 'AKAV', 'AKIM']

def generate_log_filename(base_name="full_market_log"):
    existing_files = [f for f in os.listdir('.') if re.match(fr"{base_name}(_\d+)?\.jsonl$", f)]
    nums = [int(re.search(r'_(\d+)', f).group(1)) for f in existing_files if re.search(r'_(\d+)', f)]
    next_num = max(nums, default=0) + 1 if existing_files else 1
    return f"{base_name}_{next_num}.jsonl"

LOG_FILE = generate_log_filename()

class PersistentDataCollector(xchange_client.XChangeClient):
    def __init__(self, host: str, username: str, password: str, fair_config: dict):
        super().__init__(host, username, password)
        self.fair_config = fair_config
        self.fair_manager = FairManager(SYMBOLS, fair_config)
        self.seen_hashes = set()

    def _hash(self, data: dict) -> str:
        key = json.dumps(data, sort_keys=True)
        return hashlib.md5(key.encode("utf-8")).hexdigest()

    async def log(self, data: dict):
        data['timestamp_local'] = time.time()
        hash_id = self._hash(data)
        if hash_id not in self.seen_hashes:
            self.seen_hashes.add(hash_id)
            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(data) + "\n")

    async def bot_handle_trade_msg(self, symbol: str, price: int, qty: int):
        self.fair_manager.update_from_trade(symbol, price, qty)
        await self.log({"type": "trade", "symbol": symbol, "price": price, "qty": qty})

    async def bot_handle_book_update(self, symbol: str):
        bids_book = {k: v for k, v in self.order_books[symbol].bids.items() if v != 0}
        asks_book = {k: v for k, v in self.order_books[symbol].asks.items() if v != 0}
        best_bid_px = max(bids_book) if bids_book else None
        best_bid_vol = bids_book[best_bid_px] if best_bid_px else None
        best_ask_px = min(asks_book) if asks_book else None
        best_ask_vol = asks_book[best_ask_px] if best_ask_px else None
        self.fair_manager.update_from_book(symbol, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol)
        await self.log({
            "type": "book",
            "symbol": symbol,
            "bids": bids_book,
            "asks": asks_book,
            "best_bid_px": best_bid_px,
            "best_ask_px": best_ask_px
        })

    async def bot_handle_news(self, news_release: dict):
        news_type = news_release.get("new_data", {}).get("type", "Unknown")
        content = news_release.get("new_data", {}).get("content", "")
        await self.log({
            "type": "news",
            "news_type": news_type,
            "content": content,
            "raw": news_release
        })


    async def bot_handle_order_fill(self, order_id: str, qty: int, price: int):
        await self.log({"type": "fill", "order_id": order_id, "qty": qty, "price": price})

    async def bot_handle_order_rejected(self, order_id: str, reason: str):
        await self.log({"type": "rejection", "order_id": order_id, "reason": reason})

    async def bot_handle_cancel_response(self, order_id: str, success: bool, error: Optional[str]):
        await self.log({"type": "cancel", "order_id": order_id, "success": success, "error": error})

    async def bot_handle_swap_response(self, swap: str, qty: int, success: bool):
        await self.log({"type": "swap", "swap": swap, "qty": qty, "success": success})

    async def start_loop(self):
        while True:
            try:
                await self.connect()
            except SystemExit:
                print("[INFO] Exchange stream ended. Reconnecting in 5s...")
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[ERROR] Unexpected error: {e}. Retrying in 5s...")
                await asyncio.sleep(5)


async def run_data_collector():
    SERVER = "3.138.154.148:3333"

    with open("credentials.json", "r") as f:
        creds = json.load(f)
    with open("config/fair_config.json", "r") as f:
        fair_config = json.load(f)

    bot = PersistentDataCollector(SERVER, creds["TEAMNAME"], creds["PASSWORD"], fair_config)
    await bot.start_loop()

if __name__ == "__main__":
    asyncio.run(run_data_collector())
