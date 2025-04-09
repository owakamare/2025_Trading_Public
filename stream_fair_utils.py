import heapq
import math
import numpy as np
from typing import Literal, List, Tuple
from collections import defaultdict, deque
from sortedcontainers import SortedDict

from treap import WeightedTreap

def _ema(cum_val, cur_val, alpha: float) -> float:
    """
    Compute exponential average of `cum_val` and `cur_val`
    """
    if(cum_val == None):
        return cur_val
    return (1 - alpha) * cum_val + alpha * cur_val

class spread_tracker:
    """
    Track best bid, ask price and mid for assets
    """
    def __init__(self, symbols: List[str]):
        INVALID_TUPLE = (None, None, None)

        self.bids = {
            symbol: INVALID_TUPLE for symbol in symbols
        }
        self.asks = {
            symbol: INVALID_TUPLE for symbol in symbols
        }
        self.timestamps = {
            symbol: None for symbol in symbols
        }
        
    def update(self, symbol: str, best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, cur_timestamp):        
        self.bids[symbol] = (best_bid_px, best_bid_vol)
        self.asks[symbol] = (best_ask_px, best_ask_vol)
        self.timestamps[symbol] = cur_timestamp

    def get(self, symbol: str):
        best_bid_px, best_bid_vol = self.bids[symbol]
        best_ask_px, best_ask_vol = self.asks[symbol]
        mid = (best_bid_px + best_ask_px) / 2.0 if all([best_bid_px, best_ask_px]) else None
        cur_timestamp = self.timestamps[symbol]

        return best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid, cur_timestamp

    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class ema_tracker:
    """
    Tracks exponential moving average of prices (optionally weighted by volume)
    """
    def __init__(self, ema_alpha: float, weight_vol: bool):
        self.cum_weight = 0
        self.ema_alpha = ema_alpha
        self.wema = None
        self.weight_vol = weight_vol

    def update(self, cur_px: float, cur_vol: int):
        if(self.weight_vol):
            self.cum_weight = (1 - self.ema_alpha) * self.cum_weight + cur_vol
            wema_alpha = cur_vol / self.cum_weight
            self.wema = _ema(self.wema, cur_px, wema_alpha)
        else:
            self.wema = _ema(self.wema, cur_px, self.ema_alpha)
    
    def get(self) -> float:
        return self.wema
    
    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class weighted_moving_window_median_tracker:
    """
    Tracks the median of over a sliding window of prices weighted by volume 
    """
    def __init__(self, constraint: Literal["TIMESTAMP", "LEN"], n: int):
        self.constraint = constraint
        self.n = n

        self.treap = WeightedTreap()
        self.window = deque([])

    def _inc_update(self):
        _, old_px, old_vol = self.window.popleft()
        self.treap.delete(old_px, old_vol)
    
    def update(self, cur_timestamp, cur_px, cur_vol):
        self.window.append((cur_timestamp, cur_px, cur_vol))
        self.treap.insert(cur_px, cur_vol)
    
        if(self.constraint == "TIMESTAMP"):
            while(len(self.window) and abs(cur_timestamp - self.window[0][0]) > self.n):
                self._inc_update()
        elif(self.constraint == "LEN"):
            while(len(self.window) > self.n):
                self._inc_update()
    
    def get(self):
        total = self.treap.total_count()
        if(total == 0):
            return None
        
        if(total % 2 == 0):
            return (self.treap.kth(total // 2) + self.treap.kth(total // 2 + 1)) / 2.0
        return self.treap.kth(total // 2 + 1)
    
    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class volatility_tracker:
    """
    Tracks volatility of asset mid price
    """
    def __init__(self, constraint: Literal["TIMESTAMP", "LEN"], n: int, book_depth: int):
        self.constraint = constraint
        self.n = n
        self.book_depth = book_depth

        self.treap = WeightedTreap()
        self.window = deque([])

    def _inc_update(self):
        _, old_volatility = self.window.popleft()
        self.treap.delete(old_volatility, 1)
    
    def update(self, cur_timestamp, mid_series):
        if(len(mid_series) <= self.book_depth):
            return
        
        mid_series = mid_series[-1 * self.book_depth:]

        volatility = np.std(np.diff(np.log(mid_series)))

        self.window.append((cur_timestamp, volatility))
        self.treap.insert(volatility, 1)
    
        if(self.constraint == "TIMESTAMP"):
            while(len(self.window) and abs(cur_timestamp - self.window[0][0]) > self.n):
                self._inc_update()
        elif(self.constraint == "LEN"):
            while(len(self.window) > self.n):
                self._inc_update()
                
    def percentile(self, percentile: float):
        total = self.treap.total_count()
        if(total == 0):
            return None

        frac = percentile * total - math.floor(percentile * total)
        lower = math.floor(percentile * total)
        upper = math.ceil(percentile * total)

        if(lower <= 0):
            return self.treap.kth(1)
        elif(lower >= total):
            return self.treap.kth(total)
        
        return (1 - frac) * self.treap.kth(lower) + frac * self.treap.kth(upper)

    def get(self, index = None):
        if(index == None):
            index = -1

        try:
            return self.window[index][1]
        except:
            return None
        
    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class weighted_fair_tracker:
    """
    Computes the weighted fair from other trackers
    """
    def __init__(self, trackers: List[object], weights: List[float]):
        self.trackers = trackers
        self.weights = weights
    
    def update(self):
        pass

    def get(self):
        total_weights = sum(self.weights)

        fairs = [tracker.get() for tracker in self.trackers]
        if(None in fairs):
            return None

        weighted_fair = sum([weight / total_weights * fair for weight, fair in zip(self.weights, fairs)])
        return weighted_fair

    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

"""
NON PRODUCTION TRACKER
"""

def _get_top_n_levels(book: dict, side: Literal["BID", "ASK"], depth: int) -> List[Tuple[float, int]]:
    if(side == "BID"):
        return heapq.nlargest(depth, book.items(), key = lambda x: x[0])
    elif(side == "ASK"):
        return heapq.nsmallest(depth, book.items(), key = lambda x: x[0])

class volume_weighted_avg_tracker:
    """
    Tracks the volume weighted average fair
    """
    def __init__(self, constraint: Literal["TIMESTAMP", "LEN"], n: int):
        self.constraint = constraint
        self.n = n

        self.window = deque([])
        self.deno = 0
        self.nume = 0

    def _inc_update(self):
        _, old_px, old_vol = self.window.popleft()
        self.deno -= old_vol
        self.nume -= old_vol * old_px
    
    def update(self, cur_timestamp, cur_px, cur_vol):
        self.window.append((cur_timestamp, cur_px, cur_vol))

        self.deno += cur_vol
        self.nume += cur_px * cur_vol

        if(self.constraint == "TIMESTAMP"):
            while(len(self.window) > 0 and abs(cur_timestamp - self.window[0][0]) > self.n):
                self._inc_update()
        elif(self.constraint == "LEN"):
            while(len(self.window) > self.n):
                self._inc_update()
    
    def get(self):
        return self.nume / self.deno if self.deno != 0 else 0
    
    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class cancellation_rate_tracker:
    """
    Tracks cancellation rate at different price
    """
    def __init__(self, ema_alpha: float, bin_width: float = 0.01, eps: float = 1e-5):
        self.eps = eps
        self.ema_alpha = ema_alpha
        self.bin_width = bin_width

        self.crs = {}
        self.cancelled = defaultdict(float)
        self.added = defaultdict(float)
    
    def _compute_bin(self, px: float) -> float:
        return round(px / self.bin_width) * self.bin_width

    def update(self, px: float, vol: float, order_type: Literal["CANCELLED", "ADDED"]):
        bin = self._compute_bin(px)

        if(order_type == "CANCELLED"):
            self.cancelled[bin] = _ema(self.cancelled.get(bin, None), vol, self.ema_alpha)
        elif(order_type == "ADDED"):
            self.added[bin] = _ema(self.added.get(bin, None), vol, self.ema_alpha)

        cur_cr = self.cancelled[bin] / (self.added[bin] + self.eps)
        self.crs[bin] = _ema(self.crs.get(bin, None), cur_cr, self.ema_alpha)

    def get(self, px: float) -> float:
        bin = self._compute_bin(px)
        return self.crs.get(bin, 0.0)
    
    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class orderflow_imbalance_tracker:
    """
    Tracks order flow imbalance weighted
    """
    def __init__(self, depth: int, normalize: bool, ema_alpha: float):
        self.depth = depth
        self.normalize = normalize
        self.ema_alpha = ema_alpha
        self.ema_score = None
        
        self.prev_bids: List[Tuple[float, int]] = []
        self.prev_asks: List[Tuple[float, int]] = []
        self.ofi_score = 0.0
    
    def update(self, bids_book: List[Tuple[float, int]], asks_book: List[Tuple[float, int]]):
        ofi = 0.0
        total_vol = 0.0

        cur_bids = _get_top_n_levels(bids_book, "BID", self.depth)
        cur_asks = _get_top_n_levels(asks_book, "ASK", self.depth)

        if(not self.prev_bids or not self.prev_asks):
            self.prev_bids = cur_bids[:self.depth]
            self.prev_asks = cur_asks[:self.depth]

        for i in range(self.depth):
            if(i < len(cur_bids)):
                cur_bid_px, cur_bid_vol = cur_bids[i]
                total_vol += cur_bid_vol
                if(i < len(self.prev_bids) and cur_bid_px == self.prev_bids[i][0]):
                    ofi += (cur_bid_vol - self.prev_bids[i][1])
                else:
                    ofi += cur_bid_vol
            
            if(i < len(cur_asks)):
                cur_ask_px, cur_ask_vol = cur_asks[i]
                total_vol += cur_ask_vol
                if(i < len(self.prev_asks) and cur_ask_px == self.prev_asks[i][0]):
                    ofi -= (cur_ask_vol - self.prev_asks[i][1])
                else:
                    ofi -= cur_ask_vol
        
        self.prev_bids = cur_bids[:self.depth]
        self.prev_asks = cur_asks[:self.depth]

        if self.normalize and total_vol > 0:
            ofi = ofi / total_vol
        
        self.ofi_score = ofi

        if(self.ema_alpha is not None):
            self.ema_score = _ema(self.ema_score, self.ofi_score, self.ema_alpha)
    
    def get(self):
        if(self.ema_alpha is not None):
            return self.ema_score
        return self.ofi_score

    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class book_imbalance_tracker:
    """
    Tracks order book imbalance
    """
    def __init__(self):
        self.imbalance_score = None
    
    def update(self, best_bid_vol: int, best_ask_vol: int):
        if(best_bid_vol + best_ask_vol == 0):
            self.imbalance_score = 0
        else:
            self.imbalance_score = (best_bid_vol - best_ask_vol) / (best_bid_vol + best_ask_vol)
    
    def get(self):
        return self.imbalance_score

    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)

class micro_price_tracker:
    """
    Compute micro price
    """
    def __init__(self):
        self.micro_price = None
    
    def update(self, best_bid_px: float, best_bid_vol: int, best_ask_px: float, best_ask_vol: int):
        if(best_ask_vol + best_bid_vol == 0):
            self.micro_price = (best_ask_px + best_bid_px) / 2
        else:
            self.micro_price = (best_ask_px * best_bid_vol + best_bid_px * best_ask_vol) / (best_ask_vol + best_bid_vol)

    def get(self) -> float:
        return self.micro_price
    
    def set_parameters(self, **params):
        for param, val in params.items():
            if(hasattr(self, param)):
                setattr(self, param, val)