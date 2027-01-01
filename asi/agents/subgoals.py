"""План через подцели (шаг 4.41): длинный ритуал — по частям.

Обычный план (asi/native/plan.cpp) — поиск в ширину по состояниям «где я, что в руках,
что недавно нажимал». На большой карте с ритуалом из 5–7 частей таких состояний слишком
много, и путь к двери не находится, даже когда модель правило знает. Здесь — иначе:
1. ориентиры — клетки кнопок, о которых говорят гипотезы двери (её ритуал и границы);
2. перебор последовательностей нажатий (до MAX_STEPS, с повторами: «нажать дважды»);
   время каждого нажатия — по кратчайшему пути между ориентирами (поиск в ширину по
   знакомой карте, только по пустым клеткам и еде: чужие кнопки и предметы — в обход);
3. каждую последовательность судит сама модель двери: верен ли ритуал (узкая граница —
   как при проходах), если прийти так и, может быть, подождать у двери (фаза). Ритуал
   недостижим — судят широкие границы: это опыт между границами, он учит при любом
   исходе. Берётся самая короткая последовательность;
4. агент идёт по ориентирам, затем — в дверь. Не вышло — план снят, опыт учит модель.
5. (шаг 4.42, explore) дверь ни разу не пустила — ритуала ещё нет, судить нечем. Тогда
   опыт: из случайных серий нажатий — та, что дальше всего от всех неудачных попыток
   (по счёту, чётности, давности и порядку кнопок): пробовать то, чего ещё не пробовал.
6. (шаг 4.43, explore с bits) ритуал есть, но план исчерпан — или знания сброшены после
   прохода: опыт там, где правдоподобные версии правила расходятся сильнее всего (info_gain).
Так ищут путь люди: «сначала к кнопке, потом ко второй, потом к двери», а не все
состояния мира сразу.
"""

from collections import deque

import numpy as np

from . import design as DS
from ..rust import rules as RS   # Rust-ядро проверки ритуалов (шаг 4.57); None — Python
from .grid import DIRS, EMPTY, FOOD, STAY

MAX_STEPS = 4          # сколько нажатий в последовательности
MAX_NODES = 4000       # сколько последовательностей судить за раз, не больше
NEAREST = 3            # сколько ближайших клеток каждого ориентира рассматривать
EXPLORE_DRAWS = 24     # сколько случайных серий сравнить для опыта до первого прохода
EXPLORE_TRIES = 4      # сколько раз подряд толкнуть дверь в опыте (покрыть фазу)
AIM_CAP = 4            # шаг 6.3: значения выражений над счётом — в [−4, 4] (дальше — одно и то же)
WALK = {EMPTY, FOOD}   # где можно идти, ничего не задев


def bfs(mp, src, goal=None):
    """Расстояния от src по знакомой карте mp (клетка -> тип), только по WALK. goal —
    клетка, в которую можно войти последней (кнопка, дверь), даже если она не WALK."""
    dist = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        if c == goal:
            continue
        for dx, dy in DIRS[:4]:
            p = (c[0] + dx, c[1] + dy)
            if p in dist:
                continue
            t = mp.get(p)
            if t in WALK or p == goal:
                dist[p] = dist[c] + 1
                q.append(p)
    return dist


def prospect(mp, seen, now, door, near):
    """Что за дверью door по знакомой карте (шаг 4.44), для выбора двери: (есть ли там
    знакомая еда, есть ли неизведанное — клетка рядом с тем, чего агент не видел, сколько
    шагов агент не видел ту сторону). Еда вырастает там, где агента нет, — чем дольше не
    видел сторону, тем вернее она там. near — куда агент дойдёт и без двери: «за дверью» —
    соседние с ней клетки вне near; seen — клетка -> когда видел."""
    far = [n for n in _near(door) if n not in near and (n not in mp or mp[n] in WALK)]
    region = set()
    for f in far:
        if f not in mp:
            return (0, 1, now)
        region |= bfs(mp, f).keys()
    if not region:
        return (0, 0, 0)
    food = any(mp.get(c) == FOOD for c in region)
    unknown = any(n not in mp for c in region for n in _near(c))
    return (int(food), int(unknown), now - max(seen.get(c, 0) for c in region))


def first_step(mp, pos, goal):
    """Первый шаг кратчайшего пути от pos к goal (номер действия) или None."""
    if pos == goal:
        return None
    dist = bfs(mp, goal, pos)                    # от цели: шаг туда, где ближе
    best = None
    for a, (dx, dy) in enumerate(DIRS[:4]):
        p = (pos[0] + dx, pos[1] + dy)
        if p in dist and (p == goal or mp.get(p) in WALK) and (best is None or dist[p] < best[0]):
            best = (dist[p], a)
    return best and best[1]


def step_off(mp, pos):
    """Шаг с клетки на соседнюю пустую (чтобы нажать ту же кнопку снова)."""
    for a, (dx, dy) in enumerate(DIRS[:4]):
        if mp.get((pos[0] + dx, pos[1] + dy)) in WALK:
            return a
    return None


def plan(agent, pos, inv, door, pt, marks, max_wait, rules, max_steps=MAX_STEPS):
    """Самая короткая последовательность (клетки кнопок + клетка двери, ожидание у двери),
    после которой верно хоть одно из правил rules (ритуал «И» модели двери pt): дверь,
    по модели, пустит. None — такой нет. max_steps — нажатий не больше (шаг 6.3: опыт-догадка)."""
    mp = agent.map
    d = Paths(mp, getattr(agent, "paths", None))
    cells = landmarks(mp, d, pos, marks)
    doors = [p for p, t in mp.items() if t == door]
    if not doors:
        return None
    nodes = [0]                                  # предел перебора: на большой карте он рос взрывом

    best = [None]
    fast = [RS.compile(list(rules)) if RS is not None else None]

    def judge(seq, at, k):
        """seq — нажатия [(тип, клетка, шаг)]; at — где я, k — сколько шагов прошло.
        Ситуация попытки одна на серию: от двери и ожидания зависит только время."""
        ctx = None
        for p in doors:
            g = d(at, p)
            if g is None:
                continue
            total = k + g
            if best[0] is not None and total >= best[0][0]:
                continue
            if ctx is None:
                ctx = arrive(agent, door, seq, 0)
            if fast[0] is not None:              # Rust: все ожидания у двери одним вызовом
                n = max_wait + 1 if best[0] is None else min(max_wait + 1, best[0][0] - total)
                try:
                    w = fast[0].first(inv, ctx["last"], ctx.get("counts", {}), ctx["me"], ctx["tries"],
                                      agent.now + total - 1, n)
                except (TypeError, OverflowError):   # не числа — дальше на Python
                    fast[0] = None
                else:
                    if w is not None:
                        best[0] = (total + w, [c for _, c, _ in seq], p, w)
                    continue
            for w in range(max_wait + 1):
                if best[0] is not None and total + w >= best[0][0]:
                    break
                ctx["t"] = agent.now + total + w - 1
                if any(pt._cond(r, inv, ctx) is True for r in rules):
                    best[0] = (total + w, [c for _, c, _ in seq], p, w)
                    break

    def grow(seq, at, k):
        nodes[0] += 1
        judge(seq, at, k)
        if len(seq) >= max_steps or nodes[0] >= MAX_NODES:
            return
        for x in marks:
            for c in cells[x]:
                if c == at:                      # та же кнопка снова: шаг с неё и назад
                    g = 2 if step_off(mp, at) is not None else None
                else:
                    g = d(at, c)
                if g is None or (best[0] is not None and k + g >= best[0][0]):
                    continue
                grow(seq + [(x, c, k + g)], c, k + g)

    grow([], pos, 0)
    if best[0] is None:
        return None
    n, way, p, w = best[0]
    return {"way": way, "door": p, "wait": w, "len": n}


class Paths:
    """Длины кратчайших путей по знакомой карте (поиск в ширину от каждой клетки — по разу).
    В кнопку или дверь входят с соседней клетки: путь до неё — до соседа и шаг. cache —
    общий словарь агента (CausalAgent.paths): между вызовами поиск повторялся в 9 случаях
    из 10; агент опустошает его при любой перемене на карте."""

    def __init__(self, mp, cache=None):
        self.mp, self.dist = mp, ({} if cache is None else cache)

    def reach(self, a):
        """Расстояния от a до всех достижимых клеток (не менять: словарь общий)."""
        if a not in self.dist:
            self.dist[a] = bfs(self.mp, a)
        return self.dist[a]

    def __call__(self, a, b):
        da = self.reach(a)
        if b in da:
            return da[b]
        best = min((da[n] for n in _near(b) if n in da), default=None)
        return None if best is None else best + 1


def landmarks(mp, d, pos, marks):
    """Клетки ориентиров: по типу — не больше NEAREST ближайших достижимых; пустые клетки
    и еда (по ним просто ходят) — не ориентиры."""
    out = {}
    for x in marks:
        if x in WALK:
            out[x] = []
            continue
        got = sorted((g, p) for p, t in mp.items() if t == x for g in [d(pos, p)] if g is not None)
        out[x] = [p for _, p in got[:NEAREST]]
    return out


def arrive(agent, door, seq, total):
    """Ситуация попытки пройти door через total шагов, если по пути нажать seq
    [(тип, клетка, шаг нажатия)]: время, когда что было, счёт после прохода."""
    now = agent.now
    last = dict(agent.last_on)
    for x, _, s in seq:
        last[x] = now + s - 1
    ctx = {"t": now + total - 1, "last": last, "tries": agent.n[door], "me": door}
    if agent.grammar:
        counts = dict(agent.since[door])
        for x, _, _ in seq:
            counts[x] = counts.get(x, 0) + 1
        ctx["counts"] = counts
    return ctx


def features(pt, marks, inv, ctx, periods):
    """Чем попытка отличается от других: для каждой кнопки — счёт после прохода, его
    чётность, давно ли нажата (корзины), и для каждой пары — какая позже."""
    out = []
    for x in marks:
        out.append(pt._cond(("count", x, 3), inv, ctx))
        out.append(pt._cond(("prog", ("n", x), ("mod", 2)), inv, ctx))
        since = pt._cond(("since", x, periods), inv, ctx)
        out.append(sum(since > b for b in (2, 5, 10)) if not isinstance(since, str) else since)
        for y in marks:
            if y != x:
                out.append(pt._cond(("after", x, y), inv, ctx))
    return tuple(out)


def explore(agent, pos, inv, door, pt, marks, rng, draws=EXPLORE_DRAWS, bits=False, design=None, avoid=None, want=None):
    """Опыт до первого прохода (шаг 4.42): правило двери ещё ничем не подсказано. Из draws
    случайных серий нажатий (каждая кнопка 0–2 раза, в случайном порядке) — та, после
    которой попытка дальше всего от всех неудачных (по features): пробовать то, чего ещё
    не пробовал. У двери — EXPLORE_TRIES попыток подряд: так покрывается и фаза цикла.
    bits (шаг 4.43): модель уже есть — сначала ожидаемые биты попыток у двери (info_gain:
    где правдоподобные версии правила расходятся), новизна — при равенстве.
    design (шаг 4.52, asi/agents/design.py): (виды частей, окна, сколько последних попыток
    помнить) — прежде всего серия с наибольшей вероятностью открыть дверь по
    правилам-кандидатам, которые не исключены недавними неудачами и проходами; новизна —
    при равенстве. avoid (шаг 4.68, опыт «по-другому»): правила, которые агент уже знает
    (ритуал и его границы), — серия, после которой не верно ни одно из них, и новизна — от
    всех прошлых попыток, и проходов тоже: искать второй путь, а не повторять первый. want
    (шаг 4.70, опыт на границе пути): правило, которое должно быть верно у двери, — вместе
    с avoid это край пути: широкая граница «да», узкая «нет»."""
    mp = agent.map
    d = Paths(mp, getattr(agent, "paths", None))
    cells = landmarks(mp, d, pos, marks)
    marks = [x for x in marks if cells[x]]
    doors = [p for p, t in mp.items() if t == door]
    if not doors or not marks:
        return None
    periods = pt.periods
    found = []                                   # (ключ, план, ситуации попыток) — для design
    fails = [features(pt, marks, i, c, periods) for i, moved, c in pt.hist
             if (avoid is not None or not moved) and c is not None]
    # новизна — наименьшее число несовпавших признаков с прошлыми неудачами; признаки — в
    # коды (равные значения — один код), сравнение — в numpy: раньше это была половина опыта
    codes = {}
    code = lambda f: [codes.setdefault(v, len(codes)) for v in f]      # noqa: E731
    past = np.array([code(h) for h in fails]) if fails else None
    # шаг 6.3 (aim): опыт, нацеленный на непонятое — серия, после которой больше всего
    # выражений над счётом (те, из которых агент сам собирает части, шаг 6.2) примут
    # значение, какого не было ни в одной попытке у этой двери: «поровну», «на одну
    # больше» — то, что случайно не наступает. И нажатий одной кнопки — до трёх
    aim = (getattr(agent, "aim", 0) and agent.n[door] >= agent.aim and getattr(pt, "arith", 0)
           and len(marks) >= 2)
    if aim:
        exprs = [(("prog", e, ("val",)), [x for x, _ in e[1]] if e[0] == "lin" else []) for e in pt._exprs(sorted(marks))]

        def vals(c):
            # значение и «все кнопки выражения нажаты»: X − Y = 0 при 0 и 0 — не то же, что при 3 и 3
            cn = c.get("counts", {})
            return [(max(-AIM_CAP, min(AIM_CAP, pt._cond(e, inv, c))), all(cn.get(x, 0) > 0 for x in xs))
                    for e, xs in exprs]
        tried = [set() for _ in exprs]
        for _, _, c in pt.hist:
            if c is not None:
                for j, v in enumerate(vals(c)):
                    tried[j].add(v)
    counts = (0, 1, 1, 2, 3) if aim else (0, 1, 1, 2)
    best = None
    for _ in range(draws):
        order = []
        for x in rng.sample(marks, len(marks)):
            order += [x] * rng.choice(counts)
        at, k, seq = pos, 0, []
        for x in order:
            if seq and seq[-1][0] == x:          # та же кнопка снова: сойти и вернуться
                g, c = (2, at) if step_off(mp, at) is not None else (None, None)
            else:
                opts = [(d(at, c), c) for c in cells[x]]
                opts = [o for o in opts if o[0] is not None]
                g, c = min(opts) if opts else (None, None)
            if g is None:
                break
            k += g
            seq.append((x, c, k))
            at = c
        else:
            ends = [(d(at, p), p) for p in doors]
            ends = [e for e in ends if e[0] is not None]
            if not ends:
                continue
            g, p = min(ends)
            if avoid is not None or want is not None:
                at_door = arrive(agent, door, seq, k + g)
                if avoid is not None and any(pt._cond(r, inv, at_door) is True for r in avoid):
                    continue                     # так дверь уже известно как открыть
                if want is not None and pt._cond(want, inv, at_door) is not True:
                    continue
            f = features(pt, marks, inv, arrive(agent, door, seq, k + g), periods)
            far = int((past != np.array(code(f))).sum(axis=1).min()) if past is not None else len(f)
            key = (far, -(k + g))
            if aim:
                new = sum(v not in s for v, s in zip(vals(arrive(agent, door, seq, k + g)), tried))
                key = (new,) + key
            if bits:
                gain = sum(pt.info_gain(inv, ctx=arrive(agent, door, seq, k + g + w))
                           for w in range(EXPLORE_TRIES))
                key = (round(gain, 3),) + key
            plan = {"way": [c for _, c, _ in seq], "door": p, "wait": 0, "len": k + g, "tries": EXPLORE_TRIES}
            if design is not None:
                found.append((key, plan, [arrive(agent, door, seq, k + g + w) for w in range(EXPLORE_TRIES)]))
            elif best is None or key > best[0]:
                best = (key, plan)
    if design is not None and found:
        kinds, wins, recent = design
        rules = DS.sample(marks, kinds, wins, periods, rng)
        hist = pt.hist[-recent:] if recent else pt.hist      # недавние свидетельства (шаг 4.54)
        fails = [c for _, moved, c in hist if not moved and c is not None]
        passes = [c for _, moved, c in hist if moved and c is not None]
        if len(pt._design_cache) > 4 * len(pt.hist) + 64:
            pt._design_cache.clear()
        sc = DS.scores(rules, fails, [f[2] for f in found], passes=passes, cache=pt._design_cache,
                       atoms=DS.universe(marks, kinds, wins, periods))
        best = max(((((round(float(v), 4),) if rules else ()) + f[0], f[1]) for v, f in zip(sc, found)),
                   key=lambda b: b[0])
    return best and best[1]


def walk(agent, door, pos, inv, pt, order, rules, max_wait):
    """Шаг 6.4: серия нажатий order (типы по порядку; та же кнопка снова — сойти и вернуться),
    потом ближайшая дверь; ожидание у неё — до max_wait, пока не верно одно из rules.
    План как у plan(), или None (не дойти, или правила не верны)."""
    mp = agent.map
    d = Paths(mp, getattr(agent, "paths", None))
    cells = landmarks(mp, d, pos, set(order))
    doors = [p for p, t in mp.items() if t == door]
    at, k, seq = pos, 0, []
    for x in order:
        if seq and seq[-1][0] == x:
            g, c = (2, at) if step_off(mp, at) is not None else (None, None)
        else:
            opts = [o for o in ((d(at, c), c) for c in cells.get(x, ())) if o[0] is not None]
            g, c = min(opts) if opts else (None, None)
        if g is None:
            return None
        k += g
        seq.append((x, c, k))
        at = c
    ends = [e for e in ((d(at, p), p) for p in doors) if e[0] is not None]
    if not ends:
        return None
    g, p = min(ends)
    ctx = arrive(agent, door, seq, k + g)
    for w in range(max_wait + 1):
        ctx["t"] = agent.now + k + g + w - 1
        if any(pt._cond(r, inv, ctx) is True for r in rules):
            return {"way": [c for _, c, _ in seq], "door": p, "wait": w, "len": k + g + w}
    return None


def _near(c):
    return [(c[0] + dx, c[1] + dy) for dx, dy in DIRS[:4]]


def act(agent, pos, macro):
    """Следующее действие по плану macro (план сдвигается сам) или None — путь пропал.
    macro["done"] — шаг в дверь сделан, план исчерпан."""
    mp = agent.map
    if macro["way"]:
        goal = macro["way"][0]
        if pos == goal:                          # стою на кнопке, а нажать её надо снова
            return step_off(mp, pos)
        a = first_step(mp, pos, goal)
        if a is not None and (pos[0] + DIRS[a][0], pos[1] + DIRS[a][1]) == goal:
            macro["way"].pop(0)
        return a
    goal = macro["door"]
    if goal is None:                             # путь без двери (шаг 4.78: к предмету, к краю карты)
        macro["done"] = True
        return None
    if goal in _near(pos):
        if macro["wait"] > 0:
            macro["wait"] -= 1
            return STAY
        macro["done"] = True
        return DIRS.index((goal[0] - pos[0], goal[1] - pos[1]))
    return first_step(mp, pos, goal)
