import math
import pickle
import time
import numpy as np
from typing import Literal, List
from collections import defaultdict

from stream_fair_utils import volatility_tracker, _ema

class MarketMaking:
    def __init__(self, config):
        #Slack
        self.slack = self._from_percentage(config['slack']) #PERCENTAGE 
        self.slack_intervals = self._from_percentage(config['slack_intervals']) #PERCENTAGE

        #Fade
        self.fade = self._from_bps(config['fade']) #BPS
        self.fade_intervals = self._from_bps(config['fade_intervals']) #BPS
        self.fade_every = self._from_percentage(config['fade_every']) #PERCENTAGE

        #Skew
        self.skew_alpha = config['skew_alpha'] #ALPHA
        self.base_vol = config['base_vol'] #POSITIONS
        self.max_position = config['max_position'] #POSITIONS
        
        #Edge
        self.base_edge = self._from_bps(config['base_edge']) #BPS

        #Tuning
        self.sigma_percentiles = self._from_percentage(config['sigma_percentiles']) #PERCENTAGE
        self.tune_ema_alpha = config['tune_ema_alpha']

        #Stale Orders
        self.stale_time = self._from_ms(config['stale_time']) #MS
        self.stale_bps = self._from_bps(config['stale_bps']) #BPS

        #Stats
        self.notional_position = 0
        self.position = 0
        self.pnl = 0

        self.notional_position_hist = []
        self.position_hist = []
        self.pnl_hist = []
        
        self.open_orders = dict()
        self.bid_px_to_open_pos = defaultdict(int)
        self.ask_px_to_open_pos = defaultdict(int)

        self.bids = []
        self.asks = []
    
    def _from_bps(self, val):
        if(isinstance(val, list)):
            return [v * 0.0001 for v in val]
        return val * 0.0001

    def _from_percentage(self, val):
        if(isinstance(val, list)):
            return [v * 0.01 for v in val]
        return val * 0.01
    
    def _from_ms(self, val):
        if(isinstance(val, list)):
            return [v * 0.001 for v in val]
        return val * 0.001
    
    def _compute_grad(self, val, param_min, param_max, param_mid):
        """
        Normalize difference between `val` and `param_mid`
        """
        param_range = param_max - param_min
        param_grad = (val - param_mid) / (param_range + 1e-10)
        return param_grad

    def _get_new_slack(self, sigma_grad: float):
        """
        Get new slack parameter based on mid price volatility
        """
        slack_range = np.diff(self.slack_intervals).item()
        slack_mid = np.mean(self.slack_intervals).item()

        new_slack = slack_mid + sigma_grad * slack_range
        new_slack = np.clip(new_slack, *self.slack_intervals)
        return new_slack

    def _get_new_fade(self, sigma_grad: float):
        """
        Get new fade parameter based on mid price volatility
        """
        fade_range = np.diff(self.fade_intervals).item()
        fade_mid = np.mean(self.fade_intervals).item()

        new_fade = fade_mid + sigma_grad * fade_range
        new_fade = np.clip(new_fade, *self.fade_intervals)
        return new_fade

    def _get_skew_volumes(self, fair):
        """
        Get new quote volume skew based on mid price volatility
        """
        max_notional_pos = fair * self.max_position
        cur_notional_pos = self.notional_position

        bid_percent = max(0.1, (1 - self.skew_alpha * cur_notional_pos / max_notional_pos))
        ask_percent = max(0.1, (1 + self.skew_alpha * cur_notional_pos / max_notional_pos))

        vol_bid = self.base_vol * bid_percent 
        vol_ask = self.base_vol * ask_percent
        return vol_bid, vol_ask

    def tune_params(self, tracker_volatility: volatility_tracker):
        """
        Update slack, fade, quote volume skew using exponential moving average, based on mid price volatility 
        """
        percent_min = self.sigma_percentiles[0]
        percent_max = self.sigma_percentiles[1]

        sigma_min = tracker_volatility.percentile(percent_min)
        sigma_max = tracker_volatility.percentile(percent_max)
        sigma_mid = tracker_volatility.percentile(0.5)
        sigma_cur = tracker_volatility.get()

        if(None in [sigma_min, sigma_mid, sigma_max, sigma_cur]):
            return
        
        sigma_grad = self._compute_grad(sigma_cur, sigma_min, sigma_max, sigma_mid)

        new_fade = self._get_new_fade(sigma_grad)
        new_slack = self._get_new_slack(sigma_grad)

        self.fade = _ema(self.fade, new_fade, self.tune_ema_alpha)
        self.slack = _ema(self.slack, new_slack, self.tune_ema_alpha)

    def generate_orders(self, fair: int, best_bid_px, best_ask_px):
        """
        Generate orders that quotes around the given fair
        """
        if(None in [fair, best_bid_px, best_ask_px]):
            return [], []
        
        if(self.bid_px_to_open_pos[best_bid_px] <= 0):
            best_bid_px += 1
        if(self.ask_px_to_open_pos[best_ask_px] <= 0):
            best_ask_px -= 1

        #Compute effective edge: base edge * slack
        eff_edge = fair * self.base_edge * self.slack
        
        #Compute quoting price
        max_notional_position = fair * self.max_position
        base_bid_px = fair - eff_edge - fair * self._from_bps(5) * self.notional_position / max_notional_position
        base_ask_px = fair + eff_edge - fair * self._from_bps(5) * self.notional_position / max_notional_position

        #Compute quoting volume skewed by notional position
        base_bid_vol, base_ask_vol = self._get_skew_volumes(fair)

        # #Compute fade price 
        # num_fade_steps = math.ceil(1 / self.fade_every)
        # bid_pxs = [round(base_bid_px - self.fade * fair * i) for i in range(num_fade_steps)]
        # ask_pxs = [round(base_ask_px + self.fade * fair * i) for i in range(num_fade_steps)]

        # #Compute fade quote volumes
        # bid_vols = [round(self.fade_every * base_bid_vol)] * (num_fade_steps - 1) + [round(base_bid_vol - self.fade_every * base_bid_vol * (num_fade_steps - 1))]
        # ask_vols = [round(self.fade_every * base_ask_vol)] * (num_fade_steps - 1) + [round(base_ask_vol - self.fade_every * base_ask_vol * (num_fade_steps - 1))]

        # #Organize orders
        # bids = []
        # for bid_px, bid_vol in zip(bid_pxs, bid_vols):
        #     if(bid_px >= best_ask_px):
        #         bid_px = min(bid_px, best_bid_px)
        #     bids.append((bid_px, bid_vol))

        # asks = []
        # for ask_px, ask_vol in zip(ask_pxs, ask_vols):
        #     if(ask_px <= best_bid_px):
        #         ask_px = max(ask_px, best_ask_px)
        #     asks.append((ask_px, ask_vol))

        # if(base_ask_px <= best_bid_px):
        #     base_ask_px = max(base_ask_px, best_ask_px)
        # if(base_bid_px >= best_ask_px):
        #     base_bid_px = min(base_bid_px, best_bid_px)

        bids = [(round(base_bid_px), round(base_bid_vol))]
        asks = [(round(base_ask_px), round(base_ask_vol))]


        return bids, asks
    
    def on_order_submit(self, cur_timestamp, order_id, vol, px, side: Literal["BID", "ASK"]):
        """
        Update open orders 
        """
        self.open_orders[order_id] = [side, vol, px, cur_timestamp]
        
        if(side == "BID"):
            self.bids.append((cur_timestamp, px, vol))
            self.bid_px_to_open_pos[px] += vol
        elif(side == "ASK"):
            self.asks.append((cur_timestamp, px, vol))
            self.ask_px_to_open_pos[px] += vol
    
    def on_order_change(self, order_id, type: Literal["FILL", "CANCEL", "REJECT"], vol = None, px = None):
        """
        Update open orders, notional positions, based on order fill/cancel/rejection
        """
        if(order_id not in self.open_orders):
            return
        
        side, original_vol, original_px, _ = self.open_orders[order_id]
        
        if(vol == None):
            vol = original_vol
        if(px == None):
            px = original_px
    
        if(type == "FILL"):
            sign = 1 if side == "BID" else -1
            net = sign * vol * px

            self.notional_position += net
            self.position += sign * vol

        self.open_orders[order_id][1] -= vol
        if(side == "BID"):
            self.bid_px_to_open_pos[px] -= vol
        elif(side == "ASK"):
            self.ask_px_to_open_pos[px] -= vol

        if(self.open_orders[order_id][1] <= 0):
            print(f"Removed {order_id} internally")
            self.open_orders.pop(order_id)

    def get_stale_orders(self, cur_mid, cur_timestamp):
        """
        Obtain stale order ids based on timestamp difference or deviation from the current mid price
        """
        if(None in [cur_mid, cur_timestamp]):
            return []
        
        order_ids = []

        for order_id in self.open_orders:
            _, _, px, timestamp = self.open_orders[order_id]
            if(abs(cur_mid - px) / cur_mid > self.stale_bps or abs(cur_timestamp - timestamp) > self.stale_time):
                order_ids.append(order_id)
            
        return order_ids
    
    def update_from_book(self, bids_book, ask_book, cur_timestamp):
        self.position_hist.append((cur_timestamp, self.position))
        self.notional_position_hist.append((cur_timestamp, self.notional_position))

        book = bids_book if self.position < 0 else ask_book

        # cur_pnl = 0
        # cur_pos = self.position
        # for px, vol in sorted((px, vol) for px, vol in book.items() if vol >= 0):

    def write_stats(self, symbol):
        with open(f"{symbol}_mm_stats", "wb") as f:
            pickle.dump((self.position_hist, self.notional_position_hist, self.bids, self.asks), f)
        print(f"Successfully written {symbol} market making stats.")