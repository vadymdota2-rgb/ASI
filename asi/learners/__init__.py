"""Реестр разумов. Новый разум: модуль в этой папке + строка в LEARNERS."""

from .baselines import NGramMix, OnlineNet, Uniform
from .core import Core
from .core2 import CoreV2

LEARNERS = {
    "uniform": Uniform,
    "ngram": NGramMix,
    "net": OnlineNet,
    "core": Core,
    "core2": CoreV2,
}
