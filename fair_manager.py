import asyncio
import pickle
import time
import numpy as np
from collections import defaultdict

from stream_fair_utils import spread_tracker, ema_tracker, micro_price_tracker, weighted_moving_window_median_tracker, volume_weighted_avg_tracker, book_imbalance_tracker, orderflow_imbalance_tracker, weighted_fair_tracker, volatility_tracker

class FairManager:
    def __init__(self, symbols, fair_config: dict, tune_config: dict):
        self.symbols = symbols
        self.fair_config = fair_config
        self.tune_config = tune_config

        self.trackers = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        self.fairs = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        self.spread_tracker = spread_tracker(symbols = self.symbols)

        for source in fair_config.keys():
            methods = fair_config[source].keys()
            for symbol in symbols:
                for method in methods:
                    tracker_class = self._get_tracker_class(fair_config[source][method]["tracker"])
                    tracker_params = fair_config[source][method]["params"]

                    if(callable(tracker_class)):
                        self.trackers[source][symbol][method] = tracker_class(**tracker_params)
                    self.fairs[source][symbol][method] = []
        
        self.weighted_fair_trackers = dict()
        weights = self.fair_config['BOOK']['WEIGHTED_FAIR']['params']['weights']
        weighted_sources = self.fair_config['BOOK']['WEIGHTED_FAIR']['params']['sources']
        weighted_methods = self.fair_config['BOOK']['WEIGHTED_FAIR']['params']['methods']

        for symbol in symbols:
            weighted_trackers = []

            for weighted_source, weighted_method in zip(weighted_sources, weighted_methods):
                weighted_trackers.append(self.trackers[weighted_source][symbol][weighted_method])
            
            self.weighted_fair_trackers[symbol] = weighted_fair_tracker(weighted_trackers, weights)
    
    def _get_tracker_class(self, name: str):
        return {
            "ema_tracker": ema_tracker,
            "micro_price_tracker": micro_price_tracker,
            "volume_weighted_avg_tracker": volume_weighted_avg_tracker,
            "weighted_moving_window_median_tracker": weighted_moving_window_median_tracker,
            "book_imbalance_tracker": book_imbalance_tracker,
            "orderflow_imbalance_tracker": orderflow_imbalance_tracker,
            "volatility_tracker": volatility_tracker,
            "weighted_fair_tracker": None,
            "spread_tracker": None
        } [name]
    
    def update_from_book(self, symbol, bids_book: dict, asks_book: dict):
        cur_timestamp = time.time()
 
        best_bid_px = max(bids_book) if len(bids_book) else None
        best_bid_vol = bids_book[best_bid_px] if best_bid_px else None

        best_ask_px = min(asks_book) if len(asks_book) else None
        best_ask_vol = asks_book[best_ask_px] if best_ask_px else None

        self.spread_tracker.update(symbol, best_bid_px, best_bid_vol, "BID")
        self.spread_tracker.update(symbol, best_ask_px, best_ask_vol, "ASK")
        best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid = self.spread_tracker.get(symbol)

        if(None in [best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid]):
            return
        
        self.fairs["BOOK"][symbol]["SPREAD"].append((cur_timestamp, self.spread_tracker.get(symbol)))

        for method, tracker in self.trackers["BOOK"][symbol].items():
            kind = self.fair_config["BOOK"][method]["kind"]

            if(kind == "EMA"):
                tracker.update(mid, 1)
            elif(kind == "SWM"):
                tracker.update(cur_timestamp, mid, 1)
            elif(kind == "MP"):
                tracker.update(best_bid_px, best_bid_vol, best_ask_px, best_ask_vol)
            elif(kind == "BOOK_IMBALANCE"):
                tracker.update(best_bid_vol, best_ask_vol)
            elif(kind == "ORDERFLOW_IMBALANCE"):
                tracker.update(bids_book, asks_book)
            elif(kind == "VOLATILITY"):
                book_depth = tracker.book_depth
                mid_serires = [e[1][4] for e in self.fairs["BOOK"][symbol]["SPREAD"][-1 * book_depth:]]
                tracker.update(cur_timestamp, mid_serires)
            
            if(kind != "VOLATILITY"):
                self.fairs["BOOK"][symbol][method].append((cur_timestamp, tracker.get()))
            else:
                sigma_percentiles = self.tune_config[symbol]['sigma_bounds']
                self.fairs["BOOK"][symbol][method].append((cur_timestamp, (tracker.get(None), tracker.get(sigma_percentiles[0]), tracker.get(sigma_percentiles[-1]))))

        self.fairs["BOOK"][symbol]["WEIGHTED_FAIR"].append((cur_timestamp, self.weighted_fair_trackers[symbol].get()))

    def update_from_trade(self, symbol: str, px: int, vol: int):
        cur_timestamp = time.time()

        for method, tracker in self.trackers["TRADE"][symbol].items():
            kind = self.fair_config["TRADE"][method]["kind"]

            if(kind in ["WEMA", "EMA"]):
                tracker.update(px, vol)
            elif(kind in ["VWAP", "SWM"]):
                tracker.update(cur_timestamp, px, vol)
            
            self.fairs["TRADE"][symbol][method].append((cur_timestamp, tracker.get()))
    
    def dynamic_tune(self, symbol: str):
        ema_weights = self.tune_config[symbol]['ema_weight']

        tracker_volatility = self.trackers['BOOK'][symbol]['VOLATILITY']
        
        sigma_percentiles = self.tune_config[symbol]['sigma_bounds']
        sigmas = [tracker_volatility.get(sigma_percentiles[0]), tracker_volatility.get(sigma_percentiles[-1])] 
        sigma_median = tracker_volatility.get(0.5)
        sigma = tracker_volatility.get(None)

        if(sigma == None or None in sigmas):
            return
        
        ema_weight_range = np.diff(ema_weights)
        sigma_range = np.diff(sigmas).item()

        if(sigmas[0] <= sigma and sigma <= sigmas[-1]):
            # new_ema_weight = self.tune_config[symbol]['initial_ema_weight']
            sigma_grad = (sigma_median - sigma) / sigma_range
        else:
            if(sigma > sigmas[-1]):
                sigma_grad = (sigma - sigmas[-1]) / sigma_range
            else:
                sigma_grad = (sigma - sigmas[0]) / sigma_range
            
        new_ema_weight = self.weighted_fair_trackers[symbol].weights[0] + sigma_grad * ema_weight_range
        new_ema_weight = np.clip(new_ema_weight, *ema_weights).item()
        
        self.weighted_fair_trackers[symbol].set_parameters(weights = [new_ema_weight, 1 - new_ema_weight])

    """
    AUXILLARY METHODS
    """
    
    def set_parameters(self, source: str, symbol: str, method: str, **params):
        if(method == "SPREAD"):
            tracker = self.spread_tracker
        elif(method == "WEIGHTED_FAIR"):
            tracker = self.weighted_fair_trackers[symbol]
        else:
            tracker = self.trackers[source][symbol].get(method)

        if tracker and hasattr(tracker, "set_parameters"):
            tracker.set_parameters(**params)
    
    def get_fair(self, source: str, symbol: str, method: str):
        if(method == "SPREAD"):
            tracker = self.spread_tracker
        elif(method == "WEIGHTED_FAIR"):
            tracker = self.weighted_fair_trackers[symbol]
        else:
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
                    cur_fairs[source][symbol][method] = self.fairs[source][symbol][method][-1]

        return cur_fairs
    
    async def write_fairs(self):
        while True:
            await asyncio.sleep(30)
            with open("fairs", "wb") as f:
                pickle.dump(self.fairs, f)
        
            print("Successfully written fairs to local")