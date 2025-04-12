import asyncio
import argparse
import json
import time
import traceback

from typing import Optional
from utcxchangelib import xchange_client

from fair_manager import FairManager
from obsolete.market_making import MarketMaking
from stream_fair_utils import _get_top_n_levels
from dlr_fair import SignatureGrowthModel

SYMBOLS = ['APT', 'DLR', 'MKJ', 'AKAV', 'AKIM']

class MyXchangeClient(xchange_client.XChangeClient):

    def __init__(self, host: str, username: str, password: str, fair_config: dict, tune_config = dict, mm_config = dict):
        super().__init__(host, username, password)

        self.fair_config = fair_config
        self.tune_config = tune_config
        self.mm_config = mm_config

        self.fair_manager = FairManager(SYMBOLS, fair_config, tune_config)
        self.mm_strategies: dict[str, MarketMaking] = dict()

        for symbol in self.mm_config:
            self.mm_strategies[symbol] = MarketMaking(self.mm_config[symbol])
        
<<<<<<< HEAD:obsolete/example_bot.py
        self.cancel_requested_ids = set()
        # self.model = SignatureGrowthModel()
=======
        self.model = SignatureGrowthModel()
>>>>>>> 47e4595 (dlr):example_bot.py
    
    async def bot_handle_trade_msg(self, symbol: str, price: int, qty: int):
        self.fair_manager.update_from_trade(symbol, price, qty)   

    async def bot_handle_book_update(self, symbol) -> None:
        cur_timestamp = time.time()
        bids_book = {k:v for k,v in self.order_books[symbol].bids.items() if v != 0}
        asks_book = {k:v for k,v in self.order_books[symbol].asks.items() if v != 0}
        
        self.fair_manager.update_from_book(symbol, bids_book, asks_book, cur_timestamp)
        if(symbol in self.mm_strategies):
            self.mm_strategies[symbol].update_from_book(bids_book, asks_book, cur_timestamp)

    async def bot_handle_cancel_response(self, order_id: str, success: bool, error: Optional[str]) -> None:
        if(success):
            self.cancel_requested_ids.remove(order_id)
            for symbol in self.mm_strategies:
                self.mm_strategies[symbol].on_order_change(order_id, type='CANCEL')
            print(f"Cancelled order {order_id} successfully ")
        else:
            print(f"Unable to cancel order {order_id}: {error}")

    async def bot_handle_order_fill(self, order_id: str, qty: int, price: int):
        print(f"Order {order_id} filled")
        for symbol in self.mm_strategies:
            self.mm_strategies[symbol].on_order_change(order_id, type='FILL', vol = qty, px = price)

    async def bot_handle_order_rejected(self, order_id: str, reason: str) -> None:
        print(f"{order_id} rejected: {reason}")
        for symbol in self.mm_strategies:
            self.mm_strategies[symbol].on_order_change(order_id, type='REJECT')

    async def bot_handle_swap_response(self, swap: str, qty: int, success: bool):
        pass

    async def bot_handle_news(self, news_release: dict):
        # Parsing the message based on what type was received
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
                self.model.v1_update_model(new_signature=new_signatures)
                v2_fair_price, confidence = self.model.v2_estimate_success_probability
                print(f"Fair price is {(self.model.v1_compute_fair_price + v2_fair_price)/2}, Confidence is {confidence}")

        else:
            #Unstructured news
            pass

    async def generate_and_submit_orders(self):
        """
        Generate orders from the market making strategy, submit them, and update market making strategy class
        """
        for symbol in SYMBOLS:
                fair = self.fair_manager.get_fair("BOOK", symbol, "WEIGHTED_FAIR")
                # fair = self.fair_manager.get_fair("BOOK", symbol, "SWM")
                if(symbol in self.mm_strategies):
                    best_bid_px, _, best_ask_px, _, mid, _ = self.fair_manager.get_fair('BOOK', symbol, 'SPREAD')
                    bids, asks = self.mm_strategies[symbol].generate_orders(fair, best_bid_px, best_ask_px)
                    for (bid_px, bid_vol), (ask_px, ask_vol) in zip(bids, asks):
                        cur_timestamp = time.time()

                        bid_order_id = await self.place_order(symbol, bid_vol, 'buy', bid_px)
                        ask_order_id = await self.place_order(symbol, ask_vol, 'sell', ask_px)
                        print(f"Submitted {bid_order_id}, {ask_order_id}")

                        self.mm_strategies[symbol].on_order_submit(cur_timestamp, bid_order_id, bid_vol, bid_px, 'BID')
                        self.mm_strategies[symbol].on_order_submit(cur_timestamp, ask_order_id, ask_vol, ask_px, 'ASK')
        
    async def cancel_stale_orders(self):
        """
        Obtain stale orders from the market making strategy, submit cancel request, and update market making strategy class
        """
        for symbol in SYMBOLS:
            if(symbol in self.mm_strategies):
                _, _, _, _, mid, _ = self.fair_manager.get_fair("BOOK", symbol, "SPREAD")
                cur_timestamp = time.time()
                
                stale_order_ids = self.mm_strategies[symbol].get_stale_orders(mid, cur_timestamp)
                for stale_order_id in stale_order_ids:
                    if(stale_order_id in self.open_orders and stale_order_id not in self.cancel_requested_ids):
                        self.order_books[symbol]
                        self.cancel_requested_ids.add(stale_order_id)
                        await self.cancel_order(stale_order_id)
    
    async def trade(self):
        """
        Continuous generate orders and cancel stale orders using the market making strategy class
        """
        await asyncio.sleep(5)
        while(True):
            await self.generate_and_submit_orders()
            await asyncio.sleep(0.1)
            await self.cancel_stale_orders()
            await asyncio.sleep(0.1)

    async def tune_params(self):
        """
        Periodically tune the market making parameters based on mid price volatility
        """
        while(True):
            for symbol in SYMBOLS:
                if(symbol in self.mm_strategies):
                    self.mm_strategies[symbol].tune_params(self.fair_manager.get_tracker("BOOK", symbol, "VOLATILITY"))
            
            await asyncio.sleep(0.2)

    async def write(self):
        """
        Write observed fairs, PnL, positions to local for analytical purposes
        """
        while(True):
            await asyncio.sleep(30)
            await asyncio.to_thread(self.fair_manager.write_fairs)

            for symbol in self.mm_strategies:
                await asyncio.to_thread(self.mm_strategies[symbol].write_stats, symbol)

    async def start(self, user_interface):
        # asyncio.create_task(self.trade())
        asyncio.create_task(self.write())
        # asyncio.create_task(self.tune_params())

        # This is where Phoenixhood will be launched if desired. There is no need to change these
        # lines, you can either remove the if or delete the whole thing depending on your purposes.
        if user_interface:
            self.launch_user_interface()
            asyncio.create_task(self.handle_queued_messages())

        try:
            await self.connect()
        except Exception as e:
            print("Connection closed")
            traceback.print_exc()

    async def view_books(self):
        while True:
            await asyncio.sleep(10)
            print()
            for security, book in self.order_books.items():
                sorted_bids = sorted((k,v) for k,v in book.bids.items() if v != 0)
                sorted_asks = sorted((k,v) for k,v in book.asks.items() if v != 0)
                bids_str = " | ".join([f"{qty} @ {price}$" for (price, qty) in sorted_bids])
                asks_str = " | ".join([f"{qty} @ {price}$" for (price, qty) in sorted_asks])
                print(f"Bids for {security}:\n{bids_str}")
                print(f"Asks for {security}:\n{asks_str}")
            print()

async def main(user_interface: bool):
    # SERVER = '127.0.0.1:8000'   # run locally
    SERVER = '3.138.154.148:3333' # run on sandbox

    with open("credentials.json", "r") as f:
        credentials = json.load(f)

    TEAMNAME = credentials["TEAMNAME"]
    PASSWORD = credentials["PASSWORD"]

    with open("config/fair_config.json", "r") as f1, open("config/tune_config.json", "r") as f2, open("config/market_making_config.json", "r") as f3:
        fair_config = json.load(f1)
        tune_config = json.load(f2)
        mm_config = json.load(f3)

    my_client = MyXchangeClient(SERVER,TEAMNAME,PASSWORD, fair_config, tune_config, mm_config)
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