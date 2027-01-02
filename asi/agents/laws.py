"""Библиотека законов: формы равенств над счётом из прошлых жизней (шаг 6.9).

В каждом новом мире агент искал закон двери заново: догадки «выражение = значение» шли по
цене описания (шаг 6.5) — короткие выражения и малые значения первыми, значения только из
заданного списка (0, ±1, ±2). Но законы одного мира похожи на законы другого: «X на сколько-то
больше Y», «вдвое X — на сколько-то больше Y». Человек, решивший десяток таких замков, следующий
пробует по образцу.

Здесь хранится ФОРМА понятого закона — без конкретных кнопок: коэффициенты выражения и
значение («(1, −1) = 4» — «одна кнопка на 4 больше другой»; пара — два таких равенства). Из
каждой жизни агент записывает только то, что понял сам: закон в ритуале двери, которая по нему
пускает (его собственный опыт, без подсказки мира).

Библиотека меняет цену описания догадки, а не веру (как память форм шага 4.25): цена —
−ln(e^−L + w · K/(K + BETA) · P(форма, значения)), где L — прежняя цена, K — жизней с понятым
законом, P — доля законов этой формы среди них, а значение — с ядром «соседние значения похожи» (e^−|v − u| по каждому
равенству): «на 5 больше» дёшево, если понятыми были «на 3» и «на 4». Пустая библиотека (или
w = 0) — цена прежняя, число в число. И значения догадок — не только из списка: ещё и около
значений библиотеки (±KERNEL_SPAN).
"""

import json
import math
import os
from collections import Counter
from pathlib import Path

BETA = 4.0          # «псевдожизни» без закона: малая библиотека весит мало
DECAY = 1.0         # ядро значения: e^−DECAY·|v − u| (нат на единицу)
KERNEL_SPAN = 2     # догадки — и в значениях около значений библиотеки, до ±2
PATH = Path(__file__).with_name("laws.json")
_CACHE = {}


def form(e, v):
    """Равенство e = v без кнопок: (коэффициенты по убыванию, значение); знак — один из двух
    равных («X − Y = 4» и «Y − X = −4» — одно)."""
    cs = tuple(sorted((c for _, c in e[1]), reverse=True))
    neg = tuple(sorted((-c for _, c in e[1]), reverse=True))
    return min((cs, v), (neg, -v))


def law(g):
    """Догадка (кортеж равенств (e, v)) -> форма закона: кортеж форм равенств по порядку."""
    return tuple(sorted(form(e, v) for e, v in g))


class LawLibrary:
    """Сколько прожитых жизней кончились понятым законом каждой формы."""

    def __init__(self, lives=0, laws=None, known=None):
        self.lives = lives
        self.laws = Counter(laws or {})
        self.known = sum(self.laws.values()) if known is None else known   # жизней с понятым законом
        self._index()

    def _index(self):
        """Законы по форме коэффициентов; значения догадок — заново при записи."""
        self._by, self._values, self._pairs = {}, {}, None
        for f, n in self.laws.items():
            self._by.setdefault(tuple(c for c, _ in f), []).append((tuple(v for _, v in f), n))

    def prior(self, g):
        """P(форма и значения догадки g) по библиотеке: среди жизней, где закон понят, — доля
        законов той же формы коэффициентов, с ядром по значениям (соседние — похожи)."""
        if not self.known:
            return 0.0
        f = law(g)
        same = self._by.get(tuple(c for c, _ in f))
        if not same:
            return 0.0
        vs = tuple(v for _, v in f)
        k = (1 - math.exp(-DECAY)) / (1 + math.exp(-DECAY))    # ядро нормировано по целым
        p = sum(n * math.prod(k * math.exp(-DECAY * abs(a - b)) for a, b in zip(vs, us)) for us, n in same)
        return p / self.known

    def values(self, coefs):
        """Значения для равенства с такими коэффициентами — около значений библиотеки."""
        cs = tuple(sorted(coefs, reverse=True))
        if cs in self._values:
            return self._values[cs]
        neg = tuple(sorted((-c for c in coefs), reverse=True))
        out = set()
        for f in self.laws:
            for c, v in f:
                for sign, want in ((1, cs), (-1, neg)):
                    if c == want:
                        out |= {sign * (v + d) for d in range(-KERNEL_SPAN, KERNEL_SPAN + 1)}
        self._values[cs] = frozenset(out)
        return self._values[cs]

    def pairs(self):
        """Пары значений (u, w) для догадок из двух равенств — около пар библиотеки."""
        if self._pairs is not None:
            return self._pairs
        out = set()
        for f in self.laws:
            if len(f) == 2:
                (_, a), (_, b) = f
                for da in range(-1, 2):
                    for db in range(-1, 2):
                        for u, w in ((a + da, b + db), (b + db, a + da)):
                            out |= {(u, w), (-u, w), (u, -w), (-u, -w)}
        self._pairs = frozenset(out)
        return self._pairs

    def record(self, found):
        """Запомнить жизнь: формы законов, которые в ней понял агент (каждая — раз)."""
        self.lives += 1
        self.known += bool(found)
        for f in set(found):
            self.laws[f] += 1
        self._index()

    def to_json(self):
        return {"lives": self.lives, "known": self.known,
                "laws": [[[list(c), v] for c, v in f] + [n] for f, n in self.laws.most_common()]}

    @classmethod
    def from_json(cls, d):
        laws = {tuple((tuple(c), v) for c, v in row[:-1]): row[-1] for row in d.get("laws", [])}
        return cls(d.get("lives", 0), laws, d.get("known"))


def load(path=None):
    """Библиотека из файла (ASI_LAWS или asi/agents/laws.json); нет файла — пустая."""
    p = Path(path or os.environ.get("ASI_LAWS") or PATH)
    if p not in _CACHE:
        _CACHE[p] = LawLibrary.from_json(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else LawLibrary()
    return _CACHE[p]


PASSED = 5          # закон понят: дверь пустила хотя бы столько раз за жизнь
RECENT = 20         # и из последних стольких попыток
RATE = 0.3          #   пустила хотя бы эту долю


def found(agent):
    """Формы законов, что агент понял в этой жизни (по своему опыту): точные равенства над
    выражениями в ритуале двери, которая по ритуалу пускает."""
    out = []
    for t, pt in agent.pass_.items():
        rite = getattr(pt, "rite", None)
        if not rite or rite[0] != "all" or agent.passes[t] < PASSED:
            continue
        last = pt.hist[-RECENT:]
        if len(last) < RECENT or sum(m for _, m, _ in last) < RATE * RECENT:
            continue
        g = tuple((a[1], lo) for a, lo, hi in rite[1]
                  if isinstance(a, tuple) and a[0] == "prog" and a[1][0] == "lin" and a[2] == ("val",) and lo == hi)
        if 1 <= len(g) <= 2:
            out.append(law(g))
    return out
