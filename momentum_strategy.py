import heapq
from collections import deque
from typing import Literal, Dict
from utcxchangelib.xchange_client import Side

def _from_percentage(val):
    return val * 0.01

class MomentumStrategy():
    def __init__(self, symbol, config):
        self.symbol = symbol

        self.trade_threshold= _from_percentage(config['trade_threshold']) #Absolute value (percentage)
        
        self.exit_loss_threshold = _from_percentage(config['exit_loss_threshold']) #Absolute value (percentage)
        self.exit_gain_threshold = _from_percentage(config['exit_gain_threshold']) #Absolute value (percentage)
        self.acceptable_cost = _from_percentage(config['acceptable_cost']) #Absolute value (percentage)

        self.base_vol = config['base_vol']

        self.window_constraint: Literal["TIMESTAMP", "LEN"] = config['window_constraint']
        self.window_len = config['window_len'] 
        self.fair_window = deque([])

        self.position = 0
        self.notional_position = 0

        self.predicted_delta = None #SIGNED percentage
        self.entry_fair = None
        self.side: Literal["LONG", "SHORT"] = None

        self.entry_order = None
        self.closing_order_id = None

        self.status: Literal["IDLE", "UNFILLED", "TRACKING", "CLOSING"] = "IDLE"

        """
        STATS
        """
        # cur return rate, cur predicted return rate, Prediction accuracy, hist average return rate
        self.sum_return_rate = 0
        self.sum_prediction_acc = 0
        self.num_trades = 0

        self.cur_return_rate = None

    def _reset(self):
        self.predicted_delta = None
        self.entry_fair = None
        self.side = None

        self.entry_order = None
        self.closing_order_id = None
        
        self.position = 0
        self.notional_position = 0

        self.cur_return_rate = None

        self.status = "IDLE"
        print(f"Reset momentum strategy for {self.symbol}")

    def has_order_id(self, order_id):
        if(self.closing_order_id == None and self.entry_order == None):
            return False
        
        has_order = False
        if(self.closing_order_id is not None):
            has_order |= (self.closing_order_id == order_id)
        
        if(self.entry_order is not None):
            has_order |= (self.entry_order['order_id'] == order_id)

        return has_order

    def on_unstructured_news_predict(self, predicted_delta: float, fair: int, bids_book: list, asks_book: list):
        predicted_delta = _from_percentage(predicted_delta)

        if(abs(predicted_delta) < self.trade_threshold or self.status != "IDLE"):
            return None
        
        # if(self.status == "TRACKING"):
        #     self.fair_window.clear()
        #     return None
    
        side =  "LONG" if predicted_delta > 0 else "SHORT"

        sign = 1 if predicted_delta > 0 else -1

        expected_gain = fair * abs(predicted_delta)
        max_entry_deviation = expected_gain * self.acceptable_cost
        limit_entry_px = fair + sign * max_entry_deviation 
        max_vol = 0
        
        if(side == "LONG"):
            book = heapq.nsmallest(self.base_vol, asks_book, key = lambda x: x[0])
        else:
            book = heapq.nlargest(self.base_vol, bids_book, key = lambda x: x[0])
        
        for px, vol in book:
            should_break = False
            if(side == "LONG"):
                should_break = px > limit_entry_px
            else:
                should_break = px < limit_entry_px
            
            if(should_break):
                break

            max_vol += vol
            if(max_vol >= self.base_vol):
                limit_entry_px = px
                break
        
        adjusted_vol = min(self.base_vol, max_vol)
        if(adjusted_vol == 0):
            return None
        
        self.predicted_delta = predicted_delta
        self.entry_fair = fair
        self.side = side

        print(f"Predicted delta for {self.symbol}: {self.predicted_delta * 100}%. Entering {self.side}: {adjusted_vol} @ ${limit_entry_px}")
        return {
            "vol": adjusted_vol,
            "px": limit_entry_px,
            "side": Side.BUY if self.side == "LONG" else Side.SELL
        }

    def on_entry_order_submit(self, order_id, vol, px, pending_filled_order_buffer: dict):
        self.entry_order = {
            "order_id": order_id,
            "side": self.side,
            "vol": vol,
            "px": px
        }
        self.status = "UNFILLED"

        if(order_id in pending_filled_order_buffer):
            pending_filled_order_buffer.pop(order_id)
            self.on_order_fill(order_id, vol, px)
    
    def on_closing_order_submit(self, order_id, pending_filled_order_buffer: dict):
        self.closing_order_id = order_id

        if(order_id in pending_filled_order_buffer):
            order = pending_filled_order_buffer.pop(order_id)
            self.on_order_fill(order_id, order['vol'], order['px'])
    
    def _update_accumulative_stats(self):
        if(self.cur_return_rate is None or self.predicted_delta is None):
            return
        
        self.sum_return_rate += self.cur_return_rate
        
        if(self.cur_return_rate > abs(self.predicted_delta)):
            self.sum_prediction_acc += 1
        else:
            cur_pred_acc = 1 - abs(self.cur_return_rate - self.predicted_delta) / (abs(self.predicted_delta) + 1e-6)
            self.sum_prediction_acc += cur_pred_acc
        
        self.num_trades += 1

    def on_order_fill(self, order_id, vol, px):
        if(order_id == self.entry_order['order_id']):        
            if(self.side == "LONG"):
                self.position += vol
                self.notional_position += vol * px
            else:
                self.position -= vol
                self.notional_position -= vol * px
            
            self.status = "TRACKING"
        if(order_id == self.closing_order_id):
            if(self.side == "LONG"):
                self.position -= vol
                self.notional_position -= vol * px
            else:
                self.position += vol
                self.notional_position += vol * px
            
            if(self.position == 0):
                self._update_accumulative_stats()
                self._reset()
    
    def get_closing_order(self):
        print(f"Closing position for {self.symbol}")
        self.status = "CLOSING"
        return {
            "vol": abs(self.position),
            "px": None,
            "side": Side.BUY if self.side == "SHORT" else Side.SELL
        }
    
    def monitor(self, fair, cur_timestamp):
        if(self.status != "TRACKING"):
            return None

        cur_return = fair * self.position - self.notional_position
        cur_return_rate = abs(cur_return / self.notional_position)
        self.cur_return_rate = cur_return_rate

        exit_gain_rate = abs(self.predicted_delta * (1 + self.exit_gain_threshold))

        expected_return = self.entry_fair * abs(self.predicted_delta)
        tolerable_return = expected_return * (1 - self.acceptable_cost)

        if(cur_return_rate > exit_gain_rate):
            print(f"Exiting {self.side} {self.symbol} | Entry fair {self.entry_fair} | Cur fair {fair} | Cur return/rate {cur_return}$, {cur_return_rate*100:.2f}% | Predicted Delta {self.predicted_delta * 100:.2f}")
            return self.get_closing_order()

        self.fair_window.append((cur_timestamp, fair))

        if(self.window_constraint == "TIMESTAMP"):
            while(len(self.fair_window) and self.fair_window[0][0] < cur_timestamp - self.window_len):
                self.fair_window.popleft()
        elif(self.window_constraint == "LEN"):
            while(len(self.fair_window) and len(self.fair_window) > self.window_len):
                self.fair_window.popleft()

        if(self.side == "LONG"):
            cum_return_drop = min([(cur_fair - self.fair_window[0][1]) / self.fair_window[0][1] for _, cur_fair in self.fair_window])
        else:
            cum_return_drop = min([(self.fair_window[0][1] - cur_fair) / self.fair_window[0][1] for _, cur_fair in self.fair_window])
        

        if(cur_return < tolerable_return and cum_return_drop < -1 * self.exit_loss_threshold):
            print(f"Exiting {self.side} {self.symbol} | Entry fair {self.entry_fair} | Cur fair {fair} | Cur return {cur_return} | Cur Cum Return Drop {cum_return_drop*100:.2f} | Predicted Delta {self.predicted_delta * 100:.2f} | Tolerable Return {tolerable_return}")
            return self.get_closing_order()

        return None
    
    def get_stats(self):
        cur_predicted_price_delta = f"{self.predicted_delta * 100:.2f}" if (self.predicted_delta is not None) else "N/A"
        cur_return_rate = f"{self.cur_return_rate * 100:.2f}%" if (self.cur_return_rate is not None) else "N/A"
        avg_return_rate = f"{self.sum_return_rate / self.num_trades * 100:.2f}%" if (self.num_trades > 0) else "N/A"
        avg_pred_acc = f"{self.sum_prediction_acc / self.num_trades * 100:.2f}%" if (self.num_trades > 0) else "N/A"

        stats = {
            "Symbol": self.symbol,
            "Predicted Price Delta": cur_predicted_price_delta,
            "Current Return Rate": cur_return_rate,
            "Average Return Rate": avg_return_rate,
            "Prediction Accuracy": avg_pred_acc,
            "Base Volume": str(self.base_vol)
        }

        formatted_stats = {
            k: v + " " * (len(k) - len(v)) for k,v in stats.items()
        }

        return formatted_stats