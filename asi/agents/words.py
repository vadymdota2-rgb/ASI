"""Первые слова (шаг 4.33, этап Я1 на пути к разговору).

Агент не знает ни одного слова заранее и не учится на чужих текстах. Слово для него —
ещё одна гипотеза о мире, как правило двери: «когда звучит w, рядом видно t». Учитель
(asi/words.py) иногда называет то, что видно, иногда ошибается или говорит невпопад,
и рядом часто видно сразу несколько вещей — какая из них названа, агент выясняет сам,
сравнивая ситуации (так дети учат первые существительные).

Lexicon — словарь: для каждого слова и типа клетки сравнивает две гипотезы о том, как
часто t видно, когда звучит w: «w значит t» (видно почти всегда, кроме ошибок учителя)
и «w не про t» (видно так же часто, как вообще). Значение принимается, только когда
одна гипотеза намного вероятнее всех остальных и «пустого» значения: уверенно
ошибиться хуже, чем сказать «не знаю».

GoTo — тело выполняет «иди к t»: карта из собственных наблюдений, путь в ширину,
неизвестное — разведать. Двери и людей обходит (в человека не шагает никогда).
"""

import math
from collections import Counter, defaultdict, deque

from .grid import BUTTON, BUTTON2, BUTTON3, DIRS, EMPTY, FOOD, ITEMS, STAY, WALL

ERRORS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)   # как часто учитель ошибается: не знаем — перебираем
SURE = 0.95                                  # с такой вероятностью значение принимается
WALKABLE = {EMPTY, FOOD, BUTTON, BUTTON2, BUTTON3} | ITEMS


def _enc(t):
    """Значение в JSON: тип клетки — число, событие — «e:имя»."""
    return str(t) if isinstance(t, int) else "e:" + t


def _dec(s):
    return s[2:] if s.startswith("e:") else int(s)


class Lexicon:
    def __init__(self, sure=SURE, min_heard=3):
        self.sure, self.min_heard = sure, min_heard
        self.steps, self.seen = 0, Counter()        # на скольких шагах тип t был виден
        self.heard = Counter()                       # сколько раз звучало слово
        self.co = defaultdict(Counter)               # слово -> тип -> видно, когда звучало
        self._cache = {}

    def observe(self, types):
        """Каждый шаг: что видно (для частоты «вообще»)."""
        self.steps += 1
        for t in set(types):
            self.seen[t] += 1

    def hear(self, word, types):
        self.heard[word] += 1
        for t in set(types):
            self.co[word][t] += 1
        self._cache.pop(word, None)

    def _posterior(self, word):
        """Вероятности значений слова: {t: p} и p «ни про что»."""
        n = self.heard[word]
        ll = {None: 0.0}                             # «пустое» значение: всё видно как обычно
        for t, s in self.seen.items():
            if t in (EMPTY, WALL):
                continue                             # то, что видно всегда, назвать нельзя
            q = min(max((s + 0.5) / (self.steps + 1), 1e-3), 1 - 1e-3)
            k = self.co[word][t]
            # «w значит t»: при ошибке учителя (доля e) t видно как обычно, иначе — всегда
            terms = [k * math.log((1 - e + e * q) / q) + (n - k) * math.log(e) for e in ERRORS]
            m = max(terms)
            ll[t] = m + math.log(sum(math.exp(x - m) for x in terms) / len(terms))
        m = max(ll.values())
        z = sum(math.exp(v - m) for v in ll.values())
        return {t: math.exp(v - m) / z for t, v in ll.items()}

    def meaning(self, word):
        """(тип, уверенность) или None — «не знаю»."""
        if word not in self._cache:
            got = None
            if self.heard[word] >= self.min_heard:
                post = self._posterior(word)
                t, p = max(post.items(), key=lambda kv: kv[1])
                if t is not None and p >= self.sure:
                    got = (t, p)
            self._cache[word] = got
        return self._cache[word]

    def name(self, t):  # t — тип клетки или событие
        """Как назвать тип t: самое уверенное слово, которое значит t, или None."""
        best = None
        for w in self.heard:
            m = self.meaning(w)
            if m and m[0] == t and (best is None or m[1] > best[1]):
                best = (w, m[1])
        return best[0] if best else None

    def to_json(self):
        return {"steps": self.steps, "seen": {_enc(t): n for t, n in self.seen.items()},
                "heard": dict(self.heard),
                "co": {w: {_enc(t): n for t, n in c.items()} for w, c in self.co.items()}}

    @classmethod
    def from_json(cls, d):
        lex = cls()
        lex.steps = d.get("steps", 0)
        lex.seen.update({_dec(t): n for t, n in d.get("seen", {}).items()})
        lex.heard.update(d.get("heard", {}))
        for w, c in d.get("co", {}).items():
            lex.co[w].update({_dec(t): n for t, n in c.items()})
        return lex

    def known(self):
        return {w: m[0] for w in self.heard if (m := self.meaning(w))}


class GoTo:
    """Идти к клетке типа target: по своей карте, неизвестное — разведать."""

    def __init__(self, rng):
        self.rng, self.map, self.blocked = rng, {}, set()

    def see(self, obs):
        self.map.update(obs["view"])

    def failed(self, obs, a, nobs):
        if a != STAY and nobs["pos"] == obs["pos"]:
            d = DIRS[a]
            self.blocked.add((obs["pos"][0] + d[0], obs["pos"][1] + d[1]))

    def _free(self, p):
        return self.map.get(p) in WALKABLE and p not in self.blocked

    def arrived(self, obs, target):
        return target in obs["view"].values()

    def step(self, obs, target):
        """Следующий шаг к цели; если цель не на карте — к ближайшему краю неизвестного."""
        pos = obs["pos"]
        goals = {p for p, t in self.map.items() if t == target}
        near = lambda p: [(p[0] + dx, p[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        tests = [lambda p: any(q in goals for q in near(p)),          # цель на карте
                 lambda p: any(q not in self.map for q in near(p))]   # нет — край неизвестного
        for done in tests:
            prev, todo = {pos: None}, deque([pos])
            while todo:
                p = todo.popleft()
                if p != pos and done(p):
                    while prev[p] != pos:
                        p = prev[p]
                    return DIRS.index((p[0] - pos[0], p[1] - pos[1]))
                for a in range(4):
                    q = (p[0] + DIRS[a][0], p[1] + DIRS[a][1])
                    if q not in prev and self._free(q):         # в человека не шагает: не WALKABLE
                        prev[q] = p
                        todo.append(q)
        moves = [a for a in range(4) if self._free((pos[0] + DIRS[a][0], pos[1] + DIRS[a][1]))]
        return self.rng.choice(moves) if moves else STAY
