"""Реестр разумов. Новый разум: модуль в этой папке + строка в LEARNERS."""

from .baselines import NGramMix, OnlineNet, Uniform

LEARNERS = {
    "uniform": Uniform,
    "ngram": NGramMix,
    "net": OnlineNet,
}
