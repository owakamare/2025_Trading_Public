import asyncio
import pickle
import time
from collections import defaultdict

from stream_fair_utils import spread_tracker, ema_tracker, micro_price_tracker, weighted_moving_window_median_tracker, volume_weighted_avg_tracker


class FairManager:
    def __init__(self, symbols, config: dict):
        self.symbols = symbols
        self.config = config

        self.trackers = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        self.fairs = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        self.spread_tracker = spread_tracker(symbols = self.symbols)

        for source in config.keys():
            methods = config[source].keys()
            for symbol in symbols:
                for method in methods:
                    tracker_class = self._get_tracker_class(config[source][method]["tracker"])
                    tracker_params = config[source][method]["params"]

                    if(callable(tracker_class)):
                        self.trackers[source][symbol][method] = tracker_class(**tracker_params)
                    self.fairs[source][symbol][method] = []
    
    def _get_tracker_class(self, name: str):
        return {
            "ema_tracker": ema_tracker,
            "micro_price_tracker": micro_price_tracker,
            "volume_weighted_avg_tracker": volume_weighted_avg_tracker,
            "weighted_moving_window_median_tracker": weighted_moving_window_median_tracker,
            "spread_tracker": None
        } [name]
    
    def update_from_book(self, symbol, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol):
        cur_timestamp = time.time()

        self.spread_tracker.update(symbol, best_bid_px, best_bid_vol, "BID")
        self.spread_tracker.update(symbol, best_ask_px, best_ask_vol, "ASK")
        best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid = self.spread_tracker.get(symbol)

        if(None in [best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid]):
            return

        for method, tracker in self.trackers["BOOK"][symbol].items():
            kind = self.config["BOOK"][method]["kind"]

            if(kind == "EMA"):
                tracker.update(mid, 1)
            elif(kind == "SWM"):
                tracker.update(cur_timestamp, mid, 1)
            elif(kind == "MP"):
                tracker.update(best_bid_px, best_bid_vol, best_ask_px, best_ask_vol)
            
            self.fairs["BOOK"][symbol][method].append((cur_timestamp, tracker.get()))
        self.fairs["BOOK"][symbol]["SPREAD"].append((cur_timestamp, self.spread_tracker.get(symbol)))

    def update_from_trade(self, symbol: str, px: int, vol: int):
        cur_timestamp = time.time()

        for method, tracker in self.trackers["TRADE"][symbol].items():
            kind = self.config["TRADE"][method]["kind"]

            if(kind in ["WEMA", "EMA"]):
                tracker.update(px, vol)
            elif(kind in ["VWAP", "SWM"]):
                tracker.update(cur_timestamp, px, vol)
            
            self.fairs["TRADE"][symbol][method].append((cur_timestamp, tracker.get()))
    
    def set_parameters(self, source: str, symbol: str, method: str, **params):
        tracker = self.trackers[source][symbol].get(method)
        if tracker and hasattr(tracker, "set_parameters"):
            tracker.set_parameters(**params)
    
    def get_fair(self, source: str, symbol: str, method: str):
        tracker = self.trackers[source][symbol].get(method)
        if tracker:
            return tracker.get()
        return None
    
    def get_all_fairs(self):
        cur_fairs = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        for source in self.fairs.keys():
            symbols = self.fairs[source].keys()
            for symbol in symbols:
                methods = self.fairs[source][symbol].keys()
                for method in methods:
                    cur_fairs[source][symbol][method] = self.fairs[source][symbol][method]

        return cur_fairs
    
    async def write_fairs(self):
        while True:
            await asyncio.sleep(30)
            with open("fairs", "wb") as f:
                pickle.dump(self.fairs, f)
        
            print("Successfully written fairs to local")
    
