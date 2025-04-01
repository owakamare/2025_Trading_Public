from abc import ABC, abstractmethod
from typing import List

class Strategy(ABC):
    @abstractmethod
    def update_trade(self, trade_msg: dict):
        pass

    @abstractmethod
    def update_book(self, book_msg: dict):
        pass

    @abstractmethod
    def generate_orders(self) -> List:
        pass

    @abstractmethod
    def update_fair(self, new_fair: float):
        pass

    @abstractmethod
    def set_parameters(self, **params):
        pass