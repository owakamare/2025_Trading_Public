import asyncio
import argparse
import os
import time
import json
from utcxchangelib import xchange_client
from typing import Optional
from news_estimator import NewsFairEstimator
from momentum_strategy import MomentumStrategy
from fair_manager import FairManager
from dlr import SignatureGrowthModel

SYMBOLS = ['APT', 'DLR', 'MKJ', 'AKAV', 'AKIM']

class MyXchangeClient(xchange_client.XChangeClient):

    def __init__(self, host: str, username: str, password: str, momentum_config: dict, fair_config:dict, tune_config:dict):
        super().__init__(host, username, password)
       
        self.unstructured_news_fair_estimator = NewsFairEstimator()
        
        self.momentum_config = momentum_config
        self.momentum_strategies: dict[str, MomentumStrategy] = {}
        for symbol in self.momentum_config:
            self.momentum_strategies[symbol] = MomentumStrategy(symbol, self.momentum_config[symbol])

        self.fair_config = fair_config
        self.fair_manager = FairManager(SYMBOLS, self.fair_config, tune_config)

        self.pending_filled_order_buffer = {}
        self.manual_close_requests = set()
        self.enable_trading = True
        self.model = SignatureGrowthModel()

    async def read_user_input(self, file_path):
        while True:
            cmd = None
            try:
                if(os.path.exists(file_path) and os.path.getsize(file_path) > 0):
                    with open(file_path, "r", encoding="UTF-16") as f:
                        cmd = f.readline().strip()
                    os.remove(file_path)
            except Exception:
                continue
            
            if(cmd is None):
                continue
            
            cmd = cmd.split(' ')
            
            if(cmd[0] == "CLOSE" and len(cmd) == 2):
                asset = cmd[1]
                if(asset in self.momentum_strategies):
                    momentum_strategy = self.momentum_strategies[asset]
                    self.manual_close_requests.add(asset)
                    print(f"Closing {momentum_strategy.side} {asset} by user.")

                elif(asset == "ALL"):
                    for symbol in self.momentum_strategies:
                        self.manual_close_requests.add(asset)
                    print(f"Closing all positions by user")
        
            elif(cmd[0] == "STOP"):
                print(f"Closing all symbols and stopping trading by user.")
                self.enable_trading = False
                for symbol in self.momentum_config:
                    self.manual_close_requests.add(symbol)

            elif(cmd[0] == "RESUME"):
                print("Trading resumed by user.")
                self.enable_trading = True
            
            elif(cmd[0] == "STATS"):
                self.display_momentum_stats()
            
            await asyncio.sleep(0.1)

    async def bot_handle_cancel_response(self, order_id: str, success: bool, error: Optional[str]) -> None:
        order = self.open_orders[order_id]
        # print(f"{'Market' if order[2] else 'Limit'} Order ID {order_id} cancelled, {order[1]} unfilled")

    async def bot_handle_order_fill(self, order_id: str, qty: int, price: int):
        print(f"Order {order_id} fill: {qty} @ ${price}")
        
        handled = False
        for momentum_strategy in self.momentum_strategies.values():
            if(momentum_strategy.has_order_id(order_id)):
                momentum_strategy.on_order_fill(order_id, qty, price)
                handled = True
                break

        if(not handled):
            self.pending_filled_order_buffer[order_id] = {
                "vol": qty,
                "px": price,
                "timestamp": time.time()
            }

    async def bot_handle_order_rejected(self, order_id: str, reason: str) -> None:
        print(f"Order {order_id} rejected: {reason}")

    async def bot_handle_trade_msg(self, symbol: str, price: int, qty: int):
        self.fair_manager.update_from_trade(symbol, price, qty) 

    async def bot_handle_book_update(self, symbol: str) -> None:
        cur_timestamp = time.time()
        bids_book = {k:v for k,v in self.order_books[symbol].bids.items() if v != 0}
        asks_book = {k:v for k,v in self.order_books[symbol].asks.items() if v != 0}
        
        self.fair_manager.update_from_book(symbol, bids_book, asks_book, cur_timestamp)

    async def bot_handle_swap_response(self, swap: str, qty: int, success: bool):
        pass

    async def bot_handle_news(self, news_release: dict):
        if(not self.enable_trading):
            return 
        
        timestamp = news_release["timestamp"] # This is in exchange ticks not ISO or Epoch
        news_type = news_release['kind']
        news_data = news_release["new_data"]

        if news_type == "structured":
            subtype = news_data["structured_subtype"]
            symb = news_data["asset"]
            if subtype == "earnings":
                earnings = news_data["value"]
            else:
                new_signatures = news_data["new_signatures"]
                cumulative = news_data["cumulative"]
                new_signatures = news_data["new_signatures"]
                cumulative = news_data["cumulative"]
                self.model.v1_update_model(new_signatures)
                v1_fair = self.model.v1_compute_fair_price()
                v2_fair_price, confidence = self.model.v2_estimate_success_probability()
                print(f"Fair price is {(v1_fair + v2_fair_price)/2}, Confidence is {confidence}")
        else:
            content = news_data['content']
            print(f"Received unstructured news: {content}")
            updated_symbols = self.unstructured_news_fair_estimator.update(content)
            for symbol in updated_symbols:
                if(symbol not in self.momentum_strategies):
                    continue

                predicted_delta = self.unstructured_news_fair_estimator.get(symbol)

                bids_book = [(k,v) for k,v in self.order_books[symbol].bids.items() if v != 0]
                asks_book = [(k,v) for k,v in self.order_books[symbol].asks.items() if v != 0]

                fair = self.fair_manager.get_fair('BOOK', symbol, 'EMA')

                order = self.momentum_strategies[symbol].on_unstructured_news_predict(predicted_delta, fair, bids_book, asks_book)
                if(order is not None):
                    order_id = await self.place_order(symbol, order['vol'], order['side'], order['px'])
                    self.momentum_strategies[symbol].on_entry_order_submit(order_id, order['vol'], order['px'], self.pending_filled_order_buffer)

    async def trade(self):
        while(True):
            if(self.enable_trading):
                for symbol, momentum_strategy in self.momentum_strategies.items():
                    fair = self.fair_manager.get_fair('BOOK', symbol, 'EMA')
                    
                    order = momentum_strategy.monitor(fair, time.time())
                    if(order is not None):
                        order_id = await self.place_order(symbol, order['vol'], order['side'], order['px'])
                        momentum_strategy.on_closing_order_submit(order_id, self.pending_filled_order_buffer)

            for symbol in list(self.manual_close_requests):
                strategy = self.momentum_strategies.get(symbol)

                if(strategy and strategy.position != 0 and strategy.status == "TRACKING"):
                    order = strategy.get_closing_order()
                    order_id = await self.place_order(symbol, order['vol'], order['side'], order['px'])
                    strategy.on_closing_order_submit(order_id, self.pending_filled_order_buffer)
                self.manual_close_requests.remove(symbol)
            
            await asyncio.sleep(0.1)

    async def clean_pending_filled_order_buffer(self):
        obsolete_threshold = 10

        while(True):
            cur_timestamp = time.time()
            for order_id, order in self.pending_filled_order_buffer.items():
                order_timestamp = order['timestamp']
                if(abs(cur_timestamp - order_timestamp) > obsolete_threshold):
                    self.pending_filled_order_buffer.pop(order_id)
            
            await asyncio.sleep(obsolete_threshold)

    def display_momentum_stats(self):
        printed_col = False
        content = []
        for symbol, momentum_strategy in self.momentum_strategies.items():
            stats = momentum_strategy.get_stats()
            stats_keys = stats.keys()

            if(not printed_col):
                content.append(' || '.join(stats_keys))
                printed_col = True

            stats_vals = [stats[key] for key in stats_keys] 
            content.append(' || '.join(stats_vals))
        
        print(f'\n'.join(content))

    async def start(self, user_interface):
        asyncio.create_task(self.trade())
        asyncio.create_task(self.read_user_input("cmd.txt"))

        # This is where Phoenixhood will be launched if desired. There is no need to change these
        # lines, you can either remove the if or delete the whole thing depending on your purposes.
        if user_interface:
            self.launch_user_interface()
            asyncio.create_task(self.handle_queued_messages())

        await self.connect()

async def main(user_interface: bool):
    # SERVER = '127.0.0.1:8000'   # run locally
    SERVER = '3.138.154.148:3333' # run on sandbox

    with open("credentials.json", "r") as f:
        credentials = json.load(f)

    TEAMNAME = credentials["TEAMNAME"]
    PASSWORD = credentials["PASSWORD"]

    with open("config/fair_config.json", "r") as f1, open("config/tune_config.json", "r") as f2, open("config/momentum_config.json", "r") as f3:
        fair_config = json.load(f1)
        tune_config = json.load(f2)
        momentum_config = json.load(f3)

    my_client = MyXchangeClient(SERVER,TEAMNAME,PASSWORD, momentum_config, fair_config, tune_config)
    await my_client.start(user_interface)
    return

if __name__ == "__main__":

    # This parsing is unnecessary if you know whether you are using Phoenixhood.
    # It is included here so you can see how one might start the API.

    # parser = argparse.ArgumentParser(
    #     description="Script that connects client to exchange, runs algorithmic trading logic, and optionally deploys Phoenixhood"
    # )

    # parser.add_argument("--phoenixhood", required=False, default=False, type=bool, help="Starts phoenixhood API if true")
    # args = parser.parse_args()

    # user_interface = args.phoenixhood

    loop = asyncio.get_event_loop()
    result = loop.run_until_complete(main(False))