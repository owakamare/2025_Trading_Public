import asyncio
import argparse
import json

from typing import Optional
from utcxchangelib import xchange_client

from fair_manager import FairManager
from dlr_fair import SignatureGrowthModel

SYMBOLS = ['APT', 'DLR', 'MKJ', 'AKAV', 'AKIM']

class MyXchangeClient(xchange_client.XChangeClient):

    def __init__(self, host: str, username: str, password: str, fair_config: dict):
        super().__init__(host, username, password)

        self.fair_config = fair_config
        self.fair_manager = FairManager(SYMBOLS, fair_config)
        self.model = SignatureGrowthModel()
    
    async def bot_handle_trade_msg(self, symbol: str, price: int, qty: int):
        self.fair_manager.update_from_trade(symbol, price, qty)   

    async def bot_handle_book_update(self, symbol) -> None:
        bids_book = {k:v for k,v in self.order_books[symbol].bids.items() if v != 0}
        asks_book = {k:v for k,v in self.order_books[symbol].asks.items() if v != 0}

        best_bid_px = max(bids_book) if len(bids_book) else None
        best_bid_vol = bids_book[best_bid_px] if best_bid_px else None

        best_ask_px = min(asks_book) if len(asks_book) else None
        best_ask_vol = asks_book[best_ask_px] if best_ask_px else None
        
        self.fair_manager.update_from_book(symbol, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol)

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
                self.model.update_model(new_signatures)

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

    async def start(self, user_interface):
        # asyncio.create_task(self.trade())
        # asyncio.create_task(self.view_books())
        asyncio.create_task(self.fair_manager.write_fairs())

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

    with open("config/fair_config.json", "r") as f:
        fair_config = json.load(f)

    my_client = MyXchangeClient(SERVER,TEAMNAME,PASSWORD, fair_config)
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