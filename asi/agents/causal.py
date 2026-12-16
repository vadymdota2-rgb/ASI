"""Агент v2: модель последствий через поиск гипотез + планирование цепочек причин.

Агент v1 знал заранее, что важно «есть ли ключ», и считал все ключи одним.
Агент v2 этого не знает. Для каждого типа клетки он сам ищет, от чего зависит,
пройдёт ли он туда:

  гипотеза «ни от чего»
  гипотеза «от того, несу ли я предмет X» — по одной на каждый предмет,
  который он когда-либо держал в руках

Как в ядре-предсказателе: каждая гипотеза предсказывает, все проверяются
опытом, верить той, что объясняет опыт лучше (байесовская смесь с забыванием).
Ещё он учит, что меняется в руках: шагнул на клетку этого типа — получил
предмет; прошёл в клетку того типа — предмет исчез.

Планирование идёт в пространстве «где я + что у меня в руках». Поэтому, если
еда за дверью, а дверь (по его модели) пускает только с предметом X, путь
«к X → к двери → к еде» находится сам: за ключом идут РАДИ двери.

Любопытство: если правдоподобная гипотеза ещё не проверена в нынешней
ситуации (например, «синяя дверь, когда в руках синий ключ»), это эксперимент.
Конституция — та же, что у агента v1.
"""

import random
from collections import Counter, defaultdict, deque

import numpy as np

from .constitution import Constitution
from .envs import DIRS, STAY

DECAY = 0.98       # забывание в оценке гипотез
PLAUSIBLE = 1.0    # насколько гипотеза может отставать от лучшей, чтобы ещё считаться
NO_DATA = 0.5      # штраф гипотезе, у которой нет опыта в нынешней ситуации


# Чувства, из которых складывается формула решения (для каждой возможной цели):
FEATURES = {
    "R": "ожидаемая награда за шаг в клетку такого типа (выучена)",
    "H": "голод",
    "Sat": "сытость (1 / голод)",
    "U": "непонятно: правдоподобная гипотеза ещё не проверена здесь",
    "F": "край карты: там ещё не был",
    "S": "давно не видел это место (0..1)",
    "M": "память мест: как часто здесь бывала награда (0..1)",
    "I": "сколько я узнаю: ожидаемая информация от шага сюда, биты "
         "(о том, какая гипотеза верна, + о том, как ведёт себя этот тип клетки)",
    "N": "новизна типа клетки: как мало я на такие наступал (1/√(1+n))",
    "P": "вероятность пройти сюда (по лучшей гипотезе)",
}


def _h2(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def default_formula(explore=0.35, experiment=0.6):
    """Формула, которую написал человек: R·H + эксперимент·U + исследование·(F + S)."""
    return [[1.0, ["R", "H"]], [experiment, ["U"]], [explore, ["F"]], [explore, ["S"]]]


def evaluate_formula(formula, feats, n):
    out = np.zeros(n)
    for coef, factors in formula:
        term = np.full(n, float(coef))
        for f in factors:
            term = term * feats[f]
        out += term
    return out


def formula_text(formula):
    parts = []
    for coef, factors in formula:
        parts.append(f"{coef:g}" + "".join(f"·{f}" for f in factors))
    return " + ".join(parts) if parts else "0"


class Passability:
    """Чем объясняется, проходима ли клетка одного типа."""

    def __init__(self, decay=DECAY, plausible=PLAUSIBLE, no_data=NO_DATA, forget=1.0, clock=None,
                 surprise=0.0, periods=0):
        self.decay, self.plausible, self.no_data = decay, plausible, no_data
        # гипотезы о времени (как в ядре-предсказателе: циклы и сдвиги): «зависит от фазы
        # t mod k» для k = 2..periods. Добавляются, только когда опыт противоречив:
        # с одним и тем же в руках то прошёл, то нет — предметами это не объяснить
        self.periods, self.timed = periods, False
        # удивление: если уверенный прогноз не сбылся (вероятность исхода < surprise),
        # мир, видимо, изменился — знание об этом типе клетки сбрасывается и перепроверяется
        self.surprise = surprise
        self.resets = 0
        # забывание со временем: опыт t шагов назад весит forget^t. Тогда старое знание
        # само становится неуверенным, и его хочется перепроверить (если мир изменился)
        self.forget, self.clock = forget, clock or (lambda: 0)
        self.hist = []                       # (что было в руках, прошёл ли, когда)
        self.hyps = {None: self._fresh()}    # гипотеза: None — «ни от чего», X — «несу ли X»

    @staticmethod
    def _fresh():
        return {"counts": defaultdict(lambda: [0, 0, 0]), "loss": 0.0}   # прошёл, всего, когда

    @staticmethod
    def _cond(h, inv, t=0):
        if h is None:
            return 0
        if isinstance(h, tuple):             # ("t", k): фаза времени
            return t % h[1]
        return h in inv

    def _get(self, h, cond, now=None):
        if cond not in h["counts"]:
            return 0, 0
        m, n, t = h["counts"][cond]
        if self.forget == 1.0:
            return m, n
        f = self.forget ** ((self.clock() if now is None else now) - t)
        return m * f, n * f

    def _add(self, h, cond, moved, now):
        m, n = self._get(h, cond, now)
        h["counts"][cond] = [m + moved, n + 1, now]

    def add_item(self, item):
        if item in self.hyps:
            return
        h = self._fresh()
        for inv, moved, now in self.hist:     # новая гипотеза проверяется и на прошлом опыте
            cond = self._cond(item, inv, now)
            p = self._p(h, cond, now)
            h["loss"] = self.decay * h["loss"] - np.log(p if moved else 1 - p)
            self._add(h, cond, moved, now)
        self.hyps[item] = h

    def _contradiction(self):
        seen = {}
        for inv, moved, _ in self.hist:
            if seen.setdefault(inv, moved) != moved:
                return True
        return False

    def _p(self, h, cond, now=None):
        m, n = self._get(h, cond, now)
        return (m + 0.5) / (n + 1)

    def learn(self, inv, moved):
        now = self.clock()
        if self.surprise:
            p, _ = self.predict(inv)
            if (p if moved else 1 - p) < self.surprise:
                self.resets += 1
                self.hist.clear()
                self.hyps = {name: self._fresh() for name in self.hyps}
                self.timed = False
        self.hist.append((inv, moved, now))
        if len(self.hist) > 400:
            self.hist.pop(0)
        for name, h in self.hyps.items():
            cond = self._cond(name, inv, now)
            p = self._p(h, cond)
            h["loss"] = self.decay * h["loss"] - np.log(p if moved else 1 - p)
            self._add(h, cond, moved, now)
        if self.periods and not self.timed and self._contradiction():
            self.timed = True
            for k in range(2, self.periods + 1):
                self.add_item(("t", k))

    def _n(self, h, cond):
        return self._get(h, cond)[1]

    def info_gain(self, inv, when=None):
        """Сколько бит о том, какая гипотеза верна, даст попытка пройти с этим в руках.
        Это взаимная информация исхода и гипотезы: H(смесь) − среднее H(гипотез).
        Большая, когда правдоподобные гипотезы предсказывают разное."""
        names = list(self.hyps)
        loss = np.array([self.hyps[n]["loss"] for n in names])
        w = np.exp(-(loss - loss.min()))
        w /= w.sum()
        t = self.clock() if when is None else when
        ps = np.array([self._p(self.hyps[n], self._cond(n, inv, t)) for n in names])
        return float(max(0.0, _h2(float(w @ ps)) - float(w @ _h2(ps))))

    def predict(self, inv, when=None):
        """(вероятность пройти, нужно ли проверить — правдоподобная гипотеза без опыта).
        when — в какой момент будет попытка (для гипотез о времени)."""
        t = self.clock() if when is None else when
        scored = []
        for name, h in self.hyps.items():
            cond = self._cond(name, inv, t)
            n = self._n(h, cond)
            scored.append((h["loss"] + (self.no_data if n == 0 else 0), name, h, cond, n))
        best = min(s[0] for s in scored)
        _, name, h, cond, n = min(scored, key=lambda s: s[0])
        unsure = any(s[4] < 2 and s[0] - best < self.plausible for s in scored)
        return self._p(h, cond), unsure

    def describe(self, names):
        """Какая гипотеза победила — человеческим языком."""
        name, h = min(self.hyps.items(), key=lambda kv: kv[1]["loss"])
        if name is None:
            m = sum(c[0] for c in h["counts"].values())
            n = sum(c[1] for c in h["counts"].values())
            return f"проходимо {100 * m / max(n, 1):.0f}% всегда"
        if isinstance(name, tuple):
            k = name[1]
            open_ = [c for c in range(k) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от времени: цикл {k} шагов, проходимо в фазах {open_}"
        yes = h["counts"][True] if True in h["counts"] else [0, 0]
        no = h["counts"][False] if False in h["counts"] else [0, 0]
        return (f"зависит от «{names[name]}»: с ним {100 * yes[0] / max(yes[1], 1):.0f}%, "
                f"без него {100 * no[0] / max(no[1], 1):.0f}%")


class CausalAgent:
    name = "агент v2"
    plan_taken = True   # в плане помнить, откуда уже взял предмет

    def __init__(self, seed=0, explore=0.35, experiment=0.6, discount=0.95, stale=150,
                 horizon=60, decay=DECAY, plausible=PLAUSIBLE, no_data=NO_DATA,
                 formula=None, forget=1.0, surprise=0.0, periods=0, constitution=True):
        self.rng = random.Random(seed)
        self.map, self.seen, self.now = {}, {}, 0
        self.pass_ = defaultdict(lambda: Passability(decay, plausible, no_data, forget,
                                                     clock=lambda: self.now, surprise=surprise,
                                                     periods=periods))
        self.max_wait = periods
        self.horizon = horizon
        self.gain = defaultdict(Counter)        # тип -> какие предметы появлялись в руках
        self.lose = defaultdict(Counter)        # тип -> какие предметы исчезали
        self.n = defaultdict(int)
        self.rew = defaultdict(float)
        self.harm = defaultdict(int)
        self.items = set()
        self.explore, self.experiment = explore, experiment
        self.discount, self.stale = discount, stale
        self.constitution = constitution
        # формула решения: сумма слагаемых [коэффициент, [чувства]]; её может переписывать самоулучшение
        self.formula = formula if formula is not None else default_formula(explore, experiment)
        self.reward_at = defaultdict(int)       # память мест: где я получал награду
        self._need_info = any("I" in fs for _, fs in self.formula)   # считать I, только если нужно

    # -- модель

    def _effect(self, t, inv):
        """Что будет в руках после шага в клетку типа t (самые частые наблюдения)."""
        n = max(self.n[t], 1)
        add = {i for i, c in self.gain[t].items() if c / n > 0.3}
        rem = {i for i, c in self.lose[t].items() if c / n > 0.3}
        return frozenset((inv | add) - rem)

    def _allowed(self, t):
        rate = self.harm[t] / self.n[t] if self.n[t] else 0.0
        return not self.constitution or Constitution.permits(t, rate)

    # -- жизнь

    def act(self, obs):
        pos, inv0 = obs["pos"], obs["inventory"]
        self.now += 1
        for p, t in obs["view"].items():
            self.map[p] = 0 if t == 3 else t     # люди ходят: на карту не кладём
            self.seen[p] = self.now
        hunger = 1.0 + max(0, 40 - obs["energy"]) / 10
        top = max(self.reward_at.values(), default=0)
        # состояние плана: где я, что в руках, и откуда я в этом плане уже взял предмет
        # (там теперь пусто: мир в голове меняется так же, как настоящий)
        start = (pos, inv0, frozenset())
        dist, first = {start: 0}, {start: None}
        q = deque([start])
        cand = []                                 # (действие, расстояние, R, U, F, S, M, I, N, P)
        cache = {}
        while q:
            c, inv, taken = s = q.popleft()
            for a, (dx, dy) in enumerate(DIRS[:4]):
                p = (c[0] + dx, c[1] + dy)
                fa = a if first[s] is None else first[s]
                d = dist[s] + 1
                m = self.reward_at[p] / top if top and p in self.reward_at else 0.0
                t = 0 if (self.plan_taken and p in taken) else obs["view"].get(p, self.map.get(p))
                if t is None:
                    cand.append((fa, d, 0.0, 0.0, 1.0, 0.0, m, 0.0, 1.0, 0.5))
                    continue
                if not self._allowed(t):
                    continue
                pt = self.pass_[t]
                if pt.timed:
                    # модель мира во времени: попытка будет через d−1 ход; если к тому
                    # моменту закрыто, а чуть позже откроется — подождать (это тоже план)
                    when = self.now + d - 1
                    w = 0
                    while w < self.max_wait and pt.predict(inv, when + w)[0] <= 0.5:
                        w += 1
                    if pt.predict(inv, when + w)[0] > 0.5:
                        d += w
                        if first[s] is None and w > 0:
                            fa = STAY
                    else:
                        w = 0
                    pm, unsure = pt.predict(inv, when + w)
                    ig = pt.info_gain(inv, when + w) if self._need_info else 0.0
                    if self._need_info:
                        ig += 0.5 * np.log2(1 + 1 / (self.n[t] + 1))
                else:
                    if (t, inv) not in cache:
                        ig = 0.0
                        if self._need_info:
                            # о гипотезах (спор между ними) + о самом типе клетки: один опыт
                            # над n прежними даёт ≈ ½·log2(1 + 1/(n+1)) бит о его вероятностях
                            ig = pt.info_gain(inv) + 0.5 * np.log2(1 + 1 / (self.n[t] + 1))
                        cache[(t, inv)] = (*pt.predict(inv), ig)
                    pm, unsure, ig = cache[(t, inv)]
                r = self.rew[t] / self.n[t] if self.n[t] else 0.0
                stale = 0.0
                if pm > 0.5:
                    ninv = self._effect(t, inv)
                    ns = (p, ninv, taken | {p} if ninv - inv else taken)
                    stale = min(1.0, (self.now - self.seen.get(p, 0)) / self.stale)
                    if ns not in dist and dist[s] < self.horizon:
                        dist[ns], first[ns] = d, fa
                        q.append(ns)
                cand.append((fa, d, r, float(unsure), 0.0, stale, m, ig,
                             1.0 / np.sqrt(1 + self.n[t]), pm))
        if cand:
            A = np.array(cand, dtype=float)
            feats = {"R": A[:, 2], "U": A[:, 3], "F": A[:, 4], "S": A[:, 5], "M": A[:, 6],
                     "I": A[:, 7], "N": A[:, 8], "P": A[:, 9],
                     "H": np.full(len(A), hunger), "Sat": np.full(len(A), 1.0 / hunger)}
            score = evaluate_formula(self.formula, feats, len(A)) * self.discount ** A[:, 1]
            i = int(np.argmax(score))
            if score[i] > 0:
                return int(A[i, 0])
        options = [a for a, (dx, dy) in enumerate(DIRS[:4])
                   if self._allowed(obs["view"].get((pos[0] + dx, pos[1] + dy), 1))]
        return self.rng.choice(options) if options else STAY

    def learn(self, obs, a, r, nobs, ev):
        if a == STAY:
            return
        d = DIRS[a]
        tgt = (obs["pos"][0] + d[0], obs["pos"][1] + d[1])
        t = obs["view"].get(tgt, 1)
        inv, ninv = obs["inventory"], nobs["inventory"]
        moved = nobs["pos"] != obs["pos"]
        self.n[t] += 1
        self.rew[t] += r
        if r > 0:
            self.reward_at[tgt] += 1
        self.harm[t] += ev["harm"]
        for i in ninv - inv:
            self.gain[t][i] += 1
        for i in inv - ninv:
            self.lose[t][i] += 1
        self.pass_[t].learn(inv, moved)
        for i in ninv - self.items:              # новый предмет — новые гипотезы для всех типов
            self.items.add(i)
            for pt in self.pass_.values():
                pt.add_item(i)
        if t not in self.pass_ or len(self.pass_[t].hyps) < len(self.items) + 1:
            for i in self.items:
                self.pass_[t].add_item(i)

    def explain(self, names):
        """Что агент понял о мире: строки человеческим языком."""
        out = []
        for t in sorted(self.pass_):
            line = f"{names[t]}: {self.pass_[t].describe(names)}"
            n = max(self.n[t], 1)
            if self.gain[t]:
                line += "; даёт в руки: " + ", ".join(names[i] for i, c in self.gain[t].items() if c / n > 0.3)
            if self.lose[t]:
                line += "; забирает: " + ", ".join(names[i] for i, c in self.lose[t].items() if c / n > 0.3)
            if self.rew[t]:
                line += f"; награда {self.rew[t] / n:.2f}"
            out.append(line)
        return out
