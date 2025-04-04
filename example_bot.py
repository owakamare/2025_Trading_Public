import asyncio
import argparse
import json

from typing import Optional
from utcxchangelib import xchange_client

from fair_manager import FairManager
from stream_fair_utils import _get_top_n_levels

SYMBOLS = ['APT', 'DLR', 'MKJ', 'AKAV', 'AKIM']

class MyXchangeClient(xchange_client.XChangeClient):

    def __init__(self, host: str, username: str, password: str, fair_config: dict, tune_config = dict):
        super().__init__(host, username, password)

        self.fair_config = fair_config
        self.tune_config = tune_config
        self.fair_manager = FairManager(SYMBOLS, fair_config, tune_config)
    
    async def bot_handle_trade_msg(self, symbol: str, price: int, qty: int):
        self.fair_manager.update_from_trade(symbol, price, qty)   

    async def bot_handle_book_update(self, symbol) -> None:
        bids_book = {k:v for k,v in self.order_books[symbol].bids.items() if v != 0}
        asks_book = {k:v for k,v in self.order_books[symbol].asks.items() if v != 0}
        
        self.fair_manager.update_from_book(symbol, bids_book, asks_book)

    async def bot_handle_cancel_response(self, order_id: str, success: bool, error: Optional[str]) -> None:
        order = self.open_orders[order_id]
        print(f"{'Market' if order[2] else 'Limit'} Order ID {order_id} cancelled, {order[1]} unfilled")

    async def bot_handle_order_fill(self, order_id: str, qty: int, price: int):
        print(f"\nOrder {order_id} with {qty} @ {price}$ filled.")

    async def bot_handle_order_rejected(self, order_id: str, reason: str) -> None:
        print("order rejected because of ", reason)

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

        else:
            #Unstructured news
            pass

    async def trade(self):
        pass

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

    async def dynamic_tune_fair_params(self):
        while(True):
            for symbol in SYMBOLS:
                self.fair_manager.dynamic_tune(symbol)
            await asyncio.sleep(1)

    async def start(self, user_interface):
        asyncio.create_task(self.fair_manager.write_fairs())
        asyncio.create_task(self.dynamic_tune_fair_params())

        # This is where Phoenixhood will be launched if desired. There is no need to change these
        # lines, you can either remove the if or delete the whole thing depending on your purposes.
        if user_interface:
            self.launch_user_interface()
            asyncio.create_task(self.handle_queued_messages())

        try:
            await self.connect()
        except Exception as e:
            print(f"Error: {e}")
            print("Connection closed")

async def main(user_interface: bool):
    # SERVER = '127.0.0.1:8000'   # run locally
    SERVER = '3.138.154.148:3333' # run on sandbox

    with open("credentials.json", "r") as f:
        credentials = json.load(f)

    TEAMNAME = credentials["TEAMNAME"]
    PASSWORD = credentials["PASSWORD"]

    with open("config/fair_config.json", "r") as f1, open("config/tune_config.json", "r") as f2:
        fair_config = json.load(f1)
        tune_config = json.load(f2)

    my_client = MyXchangeClient(SERVER,TEAMNAME,PASSWORD, fair_config, tune_config)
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