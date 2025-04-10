import math
import pickle
import time
import numpy as np
from typing import Literal, List
from collections import defaultdict

from stream_fair_utils import volatility_tracker, _ema

class AvellanedaStoikov:
    def __init__(self, config, starting_time, trade_time):
        self.starting_time = starting_time
        self.trade_time = trade_time
        self.inventory_risk_aversion = config['inverntory_risk_aversion']
        self.order_book_liquidity = config['order_book_liquidity']
        self.base_vol = config['base_vol']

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

    def generate_orders(self, mid, volatility):
        """
        Generate orders that quotes around the given fair
        """
        if(None in [mid, volatility]):
            return [], []
        
        normalized_tdelta = (self.starting_time + self.trade_time - time.time()) / self.trade_time
        
        reservation_price = mid - self.position * self.inventory_risk_aversion * (volatility ** 2) * normalized_tdelta
        spread = self.inventory_risk_aversion * (volatility ** 2) * normalized_tdelta + 2 / self.inventory_risk_aversion * math.log(1 + self.inventory_risk_aversion / self.order_book_liquidity)

        bid_px = math.round(reservation_price - spread / 2)
        ask_px = math.round(reservation_price + spread / 2)

        return [(bid_px, self.base_vol), (ask_px, self.base_vol)]
    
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
    
    def update_from_book(self, bids_book, ask_book):
        cur_timestamp = time.time()
        self.position_hist.append((cur_timestamp, self.position))
        self.notional_position_hist.append((cur_timestamp, self.notional_position))

    def write_stats(self, symbol):
        with open(f"{symbol}_mm_stats", "wb") as f:
            pickle.dump((self.position_hist, self.notional_position_hist, self.bids, self.asks), f)
        print(f"Successfully written {symbol} market making stats.")