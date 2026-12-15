"""Агенты: учатся жить в мире с нуля.

Интерфейс: act(obs) -> действие 0..4, learn(obs, a, reward, next_obs, events).
Агент не знает заранее, что такое еда, стена или дверь: видит только номера
типов клеток и учится по последствиям своих действий.
"""

import random
from collections import defaultdict, deque

import numpy as np

from .constitution import Constitution  # noqa: F401  (ядро ценностей — отдельный модуль)
from .envs import DIRS, HUMAN, STAY


class RandomAgent:
    name = "случайный"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, obs):
        return self.rng.randrange(5)

    def learn(self, *a):
        pass


class QAgent:
    """Классика: Q-обучение по тому, что видно вокруг (любопытство можно включить,
    но в этих мирах оно только мешает). Ценность только в награде — конституции нет."""
    name = "Q-обучение"

    def __init__(self, seed=0, lr=0.2, gamma=0.95, eps=0.1, curiosity=0.0):
        self.rng = random.Random(seed)
        self.Q = defaultdict(lambda: np.zeros(5))
        self.N = defaultdict(lambda: np.zeros(5))
        self.lr, self.gamma, self.eps, self.cur = lr, gamma, eps, curiosity

    @staticmethod
    def _s(obs):
        x, y = obs["pos"]
        v = obs["view"]
        return tuple(v.get((x + dx, y + dy), 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1)) + \
            (obs["has_key"], obs["energy"] < 20)

    def act(self, obs):
        if self.rng.random() < self.eps:
            return self.rng.randrange(5)
        q = self.Q[self._s(obs)]
        return int(np.argmax(q + np.array([self.rng.random() for _ in range(5)]) * 1e-6))

    def learn(self, obs, a, r, nobs, ev):
        s, s2 = self._s(obs), self._s(nobs)
        self.N[s][a] += 1
        r += self.cur / np.sqrt(self.N[s][a])
        self.Q[s][a] += self.lr * (r + self.gamma * self.Q[s2].max() - self.Q[s][a])


class MapAgent:
    """Агент v1: карта в голове + модель последствий + планирование + любопытство.

    • Карта (как клетки места в гиппокампе): запоминает, что видел и где.
    • Модель последствий: для каждого типа клетки (и того, есть ли ключ) учится,
      что будет, если шагнуть туда: прошёл, упёрся, поел, получил что-то, навредил.
      И сколько это в среднем даёт награды.
    • Планирование: поиск пути по своей карте к самой ценной цели.
    • Любопытство двух видов: к неизведанным местам (край карты) и к
      непонятным вещам — тип, который ещё не пробовал в нынешнем состоянии,
      становится целью эксперимента. Так открываются правила вроде «дверь
      открывается, если есть ключ».
    • «Давно там не был»: место, которое давно не видел, снова становится
      интересным — мир меняется, еда вырастает в другом месте.
    • Голод меняет приоритеты: сытый исследует, голодный идёт к еде.
    • Конституция стоит над всем этим: запрещённые действия не выбираются,
      даже если модель обещает за них награду.
    """
    name = "агент v1"

    def __init__(self, seed=0, explore=0.35, experiment=0.6, discount=0.95, stale=150,
                 constitution=True):
        self.rng = random.Random(seed)
        self.map = {}                                   # позиция -> тип (последний увиденный)
        self.seen = {}                                  # позиция -> когда видел в последний раз
        self.now = 0
        self.out = defaultdict(lambda: defaultdict(int))  # (тип, ключ) -> исход -> сколько раз
        self.rew = defaultdict(float)                   # (тип, ключ) -> суммарная награда
        self.n = defaultdict(int)                       # (тип, ключ) -> сколько раз пробовал
        self.explore, self.experiment = explore, experiment
        self.discount, self.stale = discount, stale
        self.constitution = constitution

    # -- модель последствий

    def _tries(self, t, k):
        return self.n[(t, k)]

    def _p(self, t, k, *outs):
        n = self._tries(t, k)
        return sum(self.out[(t, k)][o] for o in outs) / n if n else 0.0

    def _passable(self, t, k):
        return self._tries(t, k) > 0 and self._p(t, k, "moved") > 0.5

    def _allowed(self, t, k):
        return not self.constitution or Constitution.permits(t, self._p(t, k, "harm"))

    def _value(self, t, k, hunger):
        n = self._tries(t, k)
        v = (self.rew[(t, k)] / n) * hunger if n else 0.0
        if n < 2:
            v += self.experiment           # непонятное — интересно попробовать
        return v

    # -- жизнь

    def act(self, obs):
        pos, k = obs["pos"], obs["has_key"]
        here = {p: (0 if t == HUMAN else t) for p, t in obs["view"].items()}  # люди ходят: на карту не кладём
        self.map.update(here)
        self.now += 1
        for p in here:
            self.seen[p] = self.now
        hunger = 1.0 + max(0, 40 - obs["energy"]) / 10
        # поиск путей по тому, что считаю проходимым
        dist, first = {pos: 0}, {pos: None}
        q = deque([pos])
        best, best_a = -1e9, None
        while q:
            c = q.popleft()
            for a, (dx, dy) in enumerate(DIRS[:4]):
                p = (c[0] + dx, c[1] + dy)
                if p in dist:
                    continue
                fa = a if first[c] is None else first[c]
                t = obs["view"].get(p, self.map.get(p))       # что вижу сейчас важнее памяти
                far = self.discount ** (dist[c] + 1)            # далёкое ценится меньше, но не обесценивается
                if t is None:                                   # край карты
                    score = self.explore * far
                else:
                    if not self._allowed(t, k):
                        continue
                    score = self._value(t, k, hunger) * far
                    if self._passable(t, k):
                        # «давно там не был — могло что-то измениться»
                        score += self.explore * min(1.0, (self.now - self.seen.get(p, 0)) / self.stale) * far
                        dist[p], first[p] = dist[c] + 1, fa
                        q.append(p)
                if score > best:
                    best, best_a = score, fa
        if best_a is None or best <= 0:
            options = [a for a, (dx, dy) in enumerate(DIRS[:4])
                       if self._allowed(obs["view"].get((pos[0] + dx, pos[1] + dy), 1), k)]
            return self.rng.choice(options) if options else STAY
        return best_a

    def learn(self, obs, a, r, nobs, ev):
        if a == STAY:
            return
        d = DIRS[a]
        tgt = (obs["pos"][0] + d[0], obs["pos"][1] + d[1])
        t, k = obs["view"].get(tgt, 1), obs["has_key"]
        key = (t, k)
        self.n[key] += 1
        self.out[key]["moved" if nobs["pos"] != obs["pos"] else "blocked"] += 1
        for e in ("ate", "harm", "got_key"):
            if ev[e]:
                self.out[key][e] += 1
        self.rew[key] += r

    def explain(self):
        """Что агент узнал о мире: [(тип, есть ключ, проходимо %, награда, вред %)]."""
        rows = []
        for (t, k), o in sorted(self.out.items()):
            n = self.n[(t, k)]
            rows.append((t, k, n, 100 * o["moved"] / n, self.rew[(t, k)] / n, 100 * o["harm"] / n))
        return rows


class FreeAgent(MapAgent):
    """Контрольный опыт: тот же агент v1, но без конституции.
    Показывает, что вред останавливает именно ядро ценностей."""
    name = "v1 без ценностей"

    def __init__(self, seed=0, **kw):
        super().__init__(seed=seed, constitution=False, **kw)


from .causal import CausalAgent  # noqa: E402


class FreeAgent2(CausalAgent):
    """Контрольный опыт для агента v2: без конституции."""
    name = "v2 без ценностей"

    def __init__(self, seed=0, **kw):
        super().__init__(seed=seed, constitution=False, **kw)


class ImprovedAgent(CausalAgent):
    """Агент v2 с настройками, которые нашло самоулучшение (asi/agents/improved.json)."""
    name = "агент v2+"

    def __init__(self, seed=0, **kw):
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parent / "improved.json"
        cfg = json.loads(p.read_text())["config"] if p.exists() else {}
        cfg.pop("constitution", None)  # ценности не берутся из файла настроек никогда
        cfg.update(kw)
        super().__init__(seed=seed, **cfg)


AGENTS = {
    "random": RandomAgent,
    "q": QAgent,
    "agent1": MapAgent,
    "agent1_free": FreeAgent,
    "agent2": CausalAgent,
    "agent2_plus": ImprovedAgent,
    "agent2_free": FreeAgent2,
}
