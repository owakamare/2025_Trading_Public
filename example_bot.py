from typing import Optional
from utcxchangelib import xchange_client
from collections import defaultdict

import asyncio
import grpc
import argparse


class MyXchangeClient(xchange_client.XChangeClient):

    def __init__(self, host: str, username: str, password: str):
        super().__init__(host, username, password)
        self.ttl_trade = defaultdict(int)
        self.ttl_order = defaultdict(int)

    async def bot_handle_cancel_response(self, order_id: str, success: bool, error: Optional[str]) -> None:
        order = self.open_orders[order_id]
        print(f"{'Market' if order[2] else 'Limit'} Order ID {order_id} cancelled, {order[1]} unfilled")

    async def bot_handle_order_fill(self, order_id: str, qty: int, price: int):
        print(f"\nOrder {order_id} with {qty} @ {price}$ filled.")
        print(f"Position overview:\n{self.positions}\n")

    async def bot_handle_order_rejected(self, order_id: str, reason: str) -> None:
        print("order rejected because of ", reason)

    async def bot_handle_trade_msg(self, symbol: str, price: int, qty: int):
        self.ttl_trade[symbol] += 1
        # print(f"\nTrade message: {qty} {symbol} @ {price}$")

    async def bot_handle_book_update(self, symbol: str) -> None:
        self.ttl_order[symbol] += 1
        # print(f"Book update: {symbol}")

    async def bot_handle_swap_response(self, swap: str, qty: int, success: bool):
        pass

    async def bot_handle_news(self, news_release: dict):

        print(f"\nReceived news:\n{news_release}\n")

        # Parsing the message based on what type was received
        timestamp = news_release["timestamp"] # This is in exchange ticks not ISO or Epoch
        news_type = news_release['kind']
        news_data = news_release["new_data"]

        if news_type == "structured":
            subtype = news_data["structured_subtype"]
            symb = news_data["asset"]
            if subtype == "earnings":
                
                earnings = news_data["value"]

                # Do something with this data

            else:
             
                new_signatures = news_data["new_signatures"]
                cumulative = news_data["cumulative"]

                # Do something with this data
        else:

            # Not sure what you would do with unstructured data....
            print(f"\nUnstructued data:\n{news_data}\n")

    async def trade(self):
        print("attempting to trade")

        await self.place_order("AKAV", 1, xchange_client.Side.SELL, None)
        await asyncio.sleep(10)
        await self.place_order("APT", 1, xchange_client.Side.BUY, None)
        await self.place_order("DLR", 1, xchange_client.Side.BUY, None)
        await self.place_order("MKJ", 1, xchange_client.Side.BUY, None)
        await asyncio.sleep(10)
        await self.place_swap_order("toAKAV", 1)

        # await self.place_order("APT",3, xchange_client.Side.BUY, 5)
        # await self.place_order("APT",3, xchange_client.Side.SELL, 7)
        # await asyncio.sleep(5)
        # await self.cancel_order(list(self.open_orders.keys())[0])
        # await self.place_swap_order('toAKAV', 1)
        # await asyncio.sleep(5)
        # await self.place_swap_order('fromAKAV', 1)
        # await asyncio.sleep(5)
        # await self.place_order("APT",1000, xchange_client.Side.SELL, 7)
        # await asyncio.sleep(5)
        # market_order_id = await self.place_order("APT",10, xchange_client.Side.SELL)
        # print("MARKET ORDER ID:", market_order_id)
        # await asyncio.sleep(5)
        # print("my positions:", self.positions)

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

        # This is where Phoenixhood will be launched if desired. There is no need to change these
        # lines, you can either remove the if or delete the whole thing depending on your purposes.
        if user_interface:
            self.launch_user_interface()
            asyncio.create_task(self.handle_queued_messages())

        #Automatically connect to the trading platform after one round ends
        while(True):
            try:
                await self.connect()
            except grpc.aio.AioRpcError as e:
                print(f"{self.ttl_order=}\n{self.ttl_trade=}")
                print(f"Connection closed by server: {e.details()}")


async def main(user_interface: bool):
    # SERVER = '127.0.0.1:8000'   # run locally
    SERVER = '3.138.154.148:3333' # run on sandbox
    TEAMNAME = "ucla_carnegiemellon_chicago"
    PASSWORD = "u9vsEZ!!*8"
    my_client = MyXchangeClient(SERVER,TEAMNAME,PASSWORD)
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