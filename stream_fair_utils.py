from typing import Literal, List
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
        INVALID_TUPLE = (None, None)

        self.bids = {
            symbol: INVALID_TUPLE for symbol in symbols
        }
        self.asks = {
            symbol: INVALID_TUPLE for symbol in symbols
        }
        
    def update(self, symbol: str, best_px, best_vol, side: Literal["BID", "ASK"]):        
        if(side == "BID"):
            self.bids[symbol] = (best_px, best_vol)
        elif(side == "ASK"):
            self.asks[symbol] = (best_px, best_vol)

    def get(self, symbol: str):
        best_bid_px, best_bid_vol = self.bids[symbol]
        best_ask_px, best_ask_vol = self.asks[symbol]
        mid = (best_bid_px + best_ask_px) / 2.0 if all([best_bid_px, best_ask_px]) else None

        return best_bid_px, best_bid_vol, best_ask_px, best_ask_vol, mid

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

class ema_tracker:
    """
    Tracks EMA fair (optionally weighted by volume)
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