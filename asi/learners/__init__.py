"""Реестр разумов. Новый разум: модуль в этой папке + строка в LEARNERS."""

from .baselines import NGramMix, OnlineNet, Uniform
from .core import Core
from .core2 import CoreV2
from .core3 import CoreV3

LEARNERS = {
    "uniform": Uniform,
    "ngram": NGramMix,
    "net": OnlineNet,
    "core": Core,
    "core2": CoreV2,
    "core3": CoreV3,
}
