"""Интерфейс любого разума на полигоне.

Разум живёт в потоке: на каждом шаге сначала predict() — распределение
вероятностей следующего символа (массив длины V, сумма 1), затем
update(sym) — каким символ оказался на самом деле. Подсматривать в
будущее нельзя, перезапусков нет: обучение идёт всю жизнь.
"""

import numpy as np


class Learner:
    name = "без имени"

    def predict(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, sym: int) -> None:
        raise NotImplementedError
