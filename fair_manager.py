import asyncio
import pickle
import time
import numpy as np
from collections import defaultdict

from stream_fair_utils import spread_tracker, ema_tracker, micro_price_tracker, weighted_moving_window_median_tracker, volume_weighted_avg_tracker, book_imbalance_tracker, orderflow_imbalance_tracker, weighted_fair_tracker, volatility_tracker

class FairManager:
    """
    Responsible for computing fairs from multiple methods
    """
    def __init__(self, symbols, fair_config: dict, tune_config: dict):
        self.symbols = symbols
        self.fair_config = fair_config
        self.tune_config = tune_config

        #Contains tracker class objects
        self.trackers = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        #Contains computed fairs
        self.fairs = {
            "TRADE": defaultdict(dict),
            "BOOK": defaultdict(dict)
        }

        #Initialize trackers
        for source in fair_config.keys():
            methods = fair_config[source].keys()
            for symbol in symbols:
                for method in methods:
                    tracker_class = self._get_tracker_class(fair_config[source][method]["tracker"])
                    tracker_params = fair_config[source][method]["params"]

                    if(callable(tracker_class)):
                        self.trackers[source][symbol][method] = tracker_class(**tracker_params)
                    self.fairs[source][symbol][method] = []
        
        #Initialize tracker to track spread and mid price
        self.spread_tracker = spread_tracker(symbols = self.symbols)
        for symbol in self.symbols:
            self.fairs['BOOK'][symbol]['SPREAD'] = {
                "mids": [],
                "bid_pxs": [],
                "bid_vols": [],
                "ask_pxs": [],
                "ask_vols": [],
                "timestamps": []
            }

        #Initialize tracker to track a weighted sum of fairs 
        self.weighted_fair_trackers = dict()
        weights = self.fair_config['BOOK']['WEIGHTED_FAIR']['params']['weights']
        weighted_sources = self.fair_config['BOOK']['WEIGHTED_FAIR']['params']['sources']
        weighted_methods = self.fair_config['BOOK']['WEIGHTED_FAIR']['params']['methods']

        for symbol in symbols:
            weighted_trackers = []

            for weighted_source, weighted_method in zip(weighted_sources, weighted_methods):
                weighted_trackers.append(self.trackers[weighted_source][symbol][weighted_method])
            
            self.weighted_fair_trackers[symbol] = weighted_fair_tracker(weighted_trackers, weights)

    def _append_spread_fairs(self, symbol, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid, timestamp):
        pairs = {
            'mids': mid,
            'bid_pxs': best_bid_px,
            'bid_vols': best_bid_vol,
            'ask_pxs': best_ask_px,
            'ask_vols': best_ask_vol,
            'timestamps': timestamp
        }

        for k,v in pairs.items():
            self.fairs['BOOK'][symbol]['SPREAD'][k].append(v)
    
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
        } [name]
    
    def update_from_book(self, symbol, bids_book: dict, asks_book: dict, cur_timestamp):
        """
        Update fair estimation methods based on order book data
        """ 
        best_bid_px = max(bids_book) if len(bids_book) else None
        best_bid_vol = bids_book[best_bid_px] if best_bid_px else None

        best_ask_px = min(asks_book) if len(asks_book) else None
        best_ask_vol = asks_book[best_ask_px] if best_ask_px else None

        if(None in [best_bid_px, best_bid_vol, best_ask_px, best_ask_vol]):
            return
        
        self.spread_tracker.update(symbol, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, cur_timestamp)
        
        mid = (best_ask_px + best_bid_px) / 2

        for method, tracker in self.trackers["BOOK"][symbol].items():
            kind = self.fair_config["BOOK"][method]["kind"]

            #Update
            if(kind == "EMA"):
                tracker.update(mid, 1)
            elif(kind == "SWM"):
                tracker.update(cur_timestamp, mid, 1)
            elif(kind == "MP"):
                tracker.update(best_bid_px, best_bid_vol, best_ask_px, best_ask_vol)
            elif(kind == "BOOK_IMBALANCE"):
                tracker.update(best_bid_vol, best_ask_vol)
            elif(kind == "ORDERFLOW_IMBALANCE"):
                tracker.update(cur_timestamp, bids_book, asks_book)
            elif(kind == "VOLATILITY"):
                mid_serires = self.fairs["BOOK"][symbol]["SPREAD"]["mids"]
                tracker.update(cur_timestamp, mid_serires)
            
            #Get most recent price
            if(kind == "VOLATILITY"):
                sigma_percentiles = self.tune_config[symbol]['sigma_percentiles']
                self.fairs["BOOK"][symbol][method].append((cur_timestamp, (tracker.get(), tracker.percentile(sigma_percentiles[0]), tracker.percentile(sigma_percentiles[-1]))))
            elif(kind == "ORDERFLOW_IMBALANCE"):
                ofi_percentiles = self.tune_config[symbol]['ofi_percentiles']
                self.fairs["BOOK"][symbol][method].append((cur_timestamp, (tracker.get(), tracker.percentile(ofi_percentiles[0]), tracker.percentile(ofi_percentiles[-1]))))
            else:
                self.fairs["BOOK"][symbol][method].append((cur_timestamp, tracker.get()))
            
        self._append_spread_fairs(symbol, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid, cur_timestamp)
        self.fairs["BOOK"][symbol]["WEIGHTED_FAIR"].append((cur_timestamp, self.weighted_fair_trackers[symbol].get()))

    def update_from_trade(self, symbol: str, px: int, vol: int):
        """
        Update fair estimation method based on trade messages
        """
        cur_timestamp = time.time()

        for method, tracker in self.trackers["TRADE"][symbol].items():
            kind = self.fair_config["TRADE"][method]["kind"]

            if(kind in ["WEMA", "EMA"]):
                tracker.update(px, vol)
            elif(kind in ["VWAP", "SWM"]):
                tracker.update(cur_timestamp, px, vol)
            
            self.fairs["TRADE"][symbol][method].append((cur_timestamp, tracker.get()))
    
    def dynamic_tune(self, symbol: str):
        """
        Dynamically tune the weight of the weighted sum of fairs based on mid price volatility
        """
        return

        # ema_weights = self.tune_config[symbol]['ema_weight']

        # tracker_volatility = self.trackers['BOOK'][symbol]['VOLATILITY']
        
        # sigma_percentiles = self.tune_config[symbol]['sigma_bounds']
        # sigmas = [tracker_volatility.percentile(sigma_percentiles[0]), tracker_volatility.percentile(sigma_percentiles[-1])] 
        # sigma_median = tracker_volatility.percentile(0.5)
        # sigma_cur = tracker_volatility.get()

        # if(sigma_cur == None or None in sigmas):
        #     return
        
        # ema_weight_range = np.diff(ema_weights).item()
        # sigma_range = np.diff(sigmas).item()

        # if(sigmas[0] <= sigma_cur and sigma_cur <= sigmas[-1]):
        #     sigma_grad = (sigma_median - sigma_cur) / sigma_range
        # else:
        #     if(sigma_cur > sigmas[-1]):
        #         sigma_grad = (sigma_cur - sigmas[-1]) / sigma_range
        #     else:
        #         sigma_grad = (sigma_cur - sigmas[0]) / sigma_range
            
        # d_ema_weight = sigma_grad * ema_weight_range
        # d_ema_weight = np.clip(d_ema_weight, -0.1, 0.1)
        # new_ema_weight = self.weighted_fair_trackers[symbol].weights[0] + d_ema_weight
        # new_ema_weight = np.clip(new_ema_weight, *ema_weights).item()
        # print(new_ema_weight)
        
        # self.weighted_fair_trackers[symbol].set_parameters(weights = [new_ema_weight, 1 - new_ema_weight])

        ema_weights = self.tune_config[symbol]['ema_weight']

        tracker_volatility = self.trackers['BOOK'][symbol]['VOLATILITY']
        
        sigma_percentiles = self.tune_config[symbol]['sigma_bounds']
        sigmas = [tracker_volatility.percentile(sigma_percentiles[0]), tracker_volatility.percentile(sigma_percentiles[-1])] 
        sigma_median = tracker_volatility.percentile(0.5)
        
        window = 50
        if(len(tracker_volatility.window) < range + 1):
            return
        
        sigma_curs = [tracker_volatility.window[-1 * i] for i in range(1, window + 1)]
        sigma_prevs =  [tracker_volatility.window[-1 * i] for i in range(1, window + 1)]

        sigma_cur = np.mean(sigma_curs).item()
        sigma_prev = np.mean(sigma_prevs).item()

        if(sigma_cur == None or sigma_prev == None or None in sigmas):
            return
        
        ema_weight_range = np.diff(ema_weights).item()
        sigma_range = np.diff(sigmas).item()

        sign = 1 if (sigma_cur - sigma_prev) > 0 else -1

        if(sigmas[0] <= sigma_cur and sigma_cur <= sigmas[-1]):
            sigma_grad = (sigma_cur - sigma_median) / sigma_range
        elif(sigma_cur > sigmas[-1]):
            sigma_grad = (sigma_cur - sigmas[-1]) / sigma_range
        else:
            sigma_grad = (sigma_cur - sigmas[0]) / sigma_range
        sigma_grad = abs(sigma_grad)
            
        d_ema_weight = sign * sigma_grad * ema_weight_range
        d_ema_weight = np.clip(d_ema_weight, -0.2, 0.2)
        new_ema_weight = self.weighted_fair_trackers[symbol].weights[0] + d_ema_weight
        new_ema_weight = np.clip(new_ema_weight, *ema_weights).item()
        print(sign, sigma_grad, new_ema_weight)
        
        self.weighted_fair_trackers[symbol].set_parameters(weights = [new_ema_weight, 1 - new_ema_weight])

    def get_tracker(self, source, symbol, method):
        return self.trackers[source][symbol][method]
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
            return self.spread_tracker.get(symbol)
        elif(method == "WEIGHTED_FAIR"):
            tracker = self.weighted_fair_trackers[symbol]
        else:
            tracker = self.trackers[source][symbol].get(method)
        
        if tracker:
            return tracker.get()
        return None
    
    def write_fairs(self):
        with open("fairs", "wb") as f:
            pickle.dump(self.fairs, f)
        
        print("Successfully written fairs to local")