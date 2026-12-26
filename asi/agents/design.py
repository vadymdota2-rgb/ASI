"""Опыт как исключение гипотез (шаг 4.52).

До первого прохода двери у агента нет ни одного примера «пустила»: модель не знает, где
правило. Опыт 4.42 брал серию нажатий по новизне — «не похоже на прошлые неудачи». Но
серий с верным порядком, где кнопка нажата слишком давно, тоже много: новизна их не
отличает от верных.

Здесь — байесовский опыт. Агент порождает правила-кандидаты своим языком (части
«после моего прохода», «X после Y», «не старше N шагов», «нажата k раз», «нечётное число
раз», «Y не позже N после X» над ориентирами двери). Вид частей и масштаб времени берутся
из ритуалов уже понятых дверей этой жизни (перенос формы правила, form); без них — все
виды. Каждая прошлая неудача, при которой кандидат был бы верен, снижает его вес в EPS раз:
мягко, потому что попытка могла сорваться и из-за частей, которых опыт не меняет (фаза
времени, ключ в руках). Серия оценивается суммой весов кандидатов, верных хотя бы в одной
из попыток у двери: это вероятность открыть дверь при таком предположении о правилах.
Если дверь уже пускала, каждый проход, при котором кандидат ложен, снижает его вес в
EPS_PASS раз (настоящее правило было верно при каждом проходе).
"""

import numpy as np

from .hypotheses import Passability

KINDS = ("order", "after", "since", "count", "odd", "gap")
WINDOWS = (8, 10, 12, 14)     # масштаб времени, если понятых дверей нет
RULES = 600                   # сколько кандидатов
EPS = 0.3                     # во сколько раз неудача, при которой кандидат верен, снижает вес
EPS_PASS = 0.05               # и проход, при котором он ложен: правило было верно при каждом проходе


def form(rites):
    """Вид частей и масштабы времени в ритуалах понятых дверей: (виды, окна)."""
    kinds, wins = set(), set()
    for rite in rites:
        for a, lo, hi in rite[1]:
            if not isinstance(a, tuple):
                continue                         # предмет в руках: опыт его не меняет
            if a[0] == "since":
                kinds.add("since")
                wins.add(hi)
            elif a[0] in ("order", "after", "count"):
                kinds.add(a[0])
            elif a[0] == "prog" and a[1][0] == "n":
                kinds.add("odd")
            elif a[0] == "prog" and a[1][0] == "dt":
                kinds.add("gap")
                if a[2][1]:
                    wins.add(a[2][1])
    return (tuple(sorted(kinds)) or KINDS), (tuple(sorted(w for w in wins if w and w > 0)) or WINDOWS)


def sample(marks, kinds, wins, periods, rng, n=RULES):
    """n правил-кандидатов: по 2–3 части над ориентирами marks."""
    marks = sorted(marks)
    rules = []
    for _ in range(n):
        parts = {}
        for _ in range(rng.choice((2, 2, 3))):
            k = rng.choice(kinds)
            x = rng.choice(marks)
            others = [m for m in marks if m != x]
            if k in ("after", "gap") and not others:
                continue
            if k == "order":
                a, lo, hi = ("order", x), 1, 1
            elif k == "after":
                a, lo, hi = ("after", x, rng.choice(others)), 1, 1
            elif k == "since":
                a, lo, hi = ("since", x, periods), 0, rng.choice(wins)
            elif k == "count":
                a, lo, hi = ("count", x, 3), rng.choice((1, 2, 3)), 3
            elif k == "odd":
                a, lo, hi = ("prog", ("n", x), ("mod", 2)), 1, 1
            else:                                # Y не позже N шагов после X
                a, lo, hi = ("prog", ("dt", rng.choice(others), x), ("in", rng.choice(wins))), 1, 1
            parts[a] = (lo, hi)
        if parts:
            rules.append(tuple((a, lo, hi) for a, (lo, hi) in parts.items()))
    return rules


_UNIVERSE = {}


def universe(marks, kinds, wins, periods):
    """Все части, которые sample может взять для этих ориентиров, видов и окон: их значения
    в прошлых попытках считаются один раз и помнятся строкой (values). Один и тот же
    кортеж на одни и те же доводы — кэш строк узнаёт его сразу."""
    key = (tuple(sorted(marks)), tuple(kinds), tuple(wins), periods)
    if key not in _UNIVERSE:
        _UNIVERSE[key] = _universe(*key)
    return _UNIVERSE[key]


def _universe(marks, kinds, wins, periods):
    out = []
    for x in marks:
        others = [m for m in marks if m != x]
        if "order" in kinds:
            out.append(("order", x))
        if "after" in kinds:
            out += [("after", x, y) for y in others]
        if "since" in kinds:
            out.append(("since", x, periods))
        if "count" in kinds:
            out.append(("count", x, 3))
        if "odd" in kinds:
            out.append(("prog", ("n", x), ("mod", 2)))
        if "gap" in kinds:
            out += [("prog", ("dt", y, x), ("in", w)) for y in others for w in wins]
    return tuple(out)


def values(atoms, ctxs, cache=None):
    """Значения частей atoms в ситуациях ctxs: строки — ситуации, столбцы — части; NaN —
    «не было» (часть не определена). cache: id(ctx) -> (ctx, atoms, строка значений)."""
    out = np.full((len(ctxs), len(atoms)), np.nan)
    for i, c in enumerate(ctxs):
        if cache is not None:
            hit = cache.get(id(c))
            if hit is not None and hit[0] is c and hit[1] is atoms:
                out[i] = hit[2]
                continue
        for j, a in enumerate(atoms):
            v = Passability._cond(a, frozenset(), c)
            if not isinstance(v, str):
                out[i, j] = float(v)
        if cache is not None:
            cache[id(c)] = (c, atoms, out[i].copy())
    return out


def truth(rules, col, table):
    """Верно ли каждое правило в каждой ситуации: (правила × ситуации). Каждая часть с
    отрезком считается один раз; правило — «и» своих (до трёх) частей."""
    rows, where = [np.ones(table.shape[0], dtype=bool)], {}
    idx = np.zeros((len(rules), max((len(r) for r in rules), default=1)), dtype=int)
    for r, rule in enumerate(rules):
        for j, (a, lo, hi) in enumerate(rule):
            key = (a, lo, hi)
            if key not in where:
                v = table[:, col[a]]
                where[key] = len(rows)
                rows.append((v >= lo) & (v <= hi))       # NaN — ложь
            idx[r, j] = where[key]
    parts = np.array(rows)
    out = parts[idx[:, 0]]
    for j in range(1, idx.shape[1]):
        out = out & parts[idx[:, j]]
    return out


def scores(rules, fails, candidates, passes=(), eps=EPS, eps_pass=EPS_PASS, cache=None, atoms=None):
    """Вес каждого кандидата после неудач fails и проходов passes и для каждой серии — сумма
    весов тех, что верны хотя бы в одной из её попыток. candidates — список серий, серия —
    список ситуаций попыток. atoms — все части (universe), иначе — из самих кандидатов.
    Возвращает массив оценок серий (доля от суммы весов)."""
    if atoms is None:
        atoms = tuple(sorted({a for rule in rules for a, _, _ in rule}, key=repr))
    col = {a: j for j, a in enumerate(atoms)}
    w = np.ones(len(rules))
    if fails:
        w *= eps ** truth(rules, col, values(atoms, fails, cache)).sum(axis=1)
    if passes:
        w *= eps_pass ** (~truth(rules, col, values(atoms, passes, cache))).sum(axis=1)
    flat = [c for group in candidates for c in group]
    if not flat:
        return np.zeros(len(candidates))
    hit = truth(rules, col, values(atoms, flat))
    out, i = [], 0
    for group in candidates:
        out.append(float(w[hit[:, i:i + len(group)].any(axis=1)].sum()))
        i += len(group)
    total = float(w.sum()) or 1.0
    return np.array(out) / total
