"""Парное сравнение двух настроек агента на одних и тех же мирах (шаг 4.56).

    python -m asi.compare --level 16 --seeds 360:520 general=true
    python -m asi.compare --level 9-16 --seeds 1000:1020 split=false        # 8 уровней × 20 миров
    python -m asi.compare --level 15 --seeds 200:280 --base recent=0 recent=20
    python -m asi.compare --level 14 --seeds 200:240 --base recent=0,design=false design=true

Каждая жизнь — «понял правило или нет» (exam.grasped). Сумма на 80 мирах колеблется на ±5
от одного выбора миров: так шаг 4.55 выглядел ростом на мирах подбора и падением на новых.
Здесь считаются только миры, где исходы различаются: сколько выиграл новый, сколько
проиграл, и двусторонний знаковый критерий — вероятность такого перекоса, если разницы нет.
Настройка — improved.json, поверх неё --base (база) и ручки нового варианта.

--know (шаг 4.60) — ещё и знание правила без поведения (asi/probe.py) к шагам 2000 и
концу жизни: средние и знаковый критерий по мирам, где знание нового выше или ниже.
"""

import argparse
import json
import os
from math import comb
from pathlib import Path

from . import exam
from .agents.causal import CausalAgent
from .arena import live
from .curriculum import world

CONFIG = Path(__file__).resolve().parent / "agents" / "improved.json"
STEPS = 4000


def sign_test(wins, losses):
    """Двусторонний знаковый критерий: вероятность перекоса не меньше этого при равных шансах."""
    n, k = wins + losses, min(wins, losses)
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(base, new):
    """base, new: {мир: понял ли}. -> (миров, понял база, понял новый, выиграл, проиграл, p)."""
    common = sorted(set(base) & set(new))
    win = sum(new[s] and not base[s] for s in common)
    lose = sum(base[s] and not new[s] for s in common)
    return (len(common), sum(base[s] for s in common), sum(new[s] for s in common), win, lose,
            sign_test(win, lose))


KNOW_AT = (2000, STEPS - 1)


def _life(job):
    cfg, level, seed, know = job
    if know:
        from .probe import knowledge
        got, k = knowledge(cfg, level, seed, KNOW_AT)
        return (level, seed), (got, *(x[0] for x in k))
    env, _ = world(seed, level)
    agent = CausalAgent(seed=seed, **cfg)
    watch, seen = exam.grasp_watch(agent, env, STEPS)
    live(agent, env, STEPS, watch)
    return (level, seed), exam.grasped(seen)


def grasp(cfg, worlds, know=False):
    """{(уровень, мир): понял ли} для настройки cfg на мирах worlds = [(уровень, мир)];
    с know — {(уровень, мир): (понял ли, знание к шагам KNOW_AT...)}."""
    jobs = [(cfg, lv, s, know) for lv, s in worlds]
    if (os.cpu_count() or 1) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            return dict(pool.map(_life, jobs))
    return dict(map(_life, jobs))


def paired_know(base, new, i):
    """Знание к шагу KNOW_AT[i]: (среднее базы, нового, выше у нового, ниже, p)."""
    common = sorted(set(base) & set(new))
    b = [base[s][1 + i] for s in common]
    w = [new[s][1 + i] for s in common]
    win = sum(y > x for x, y in zip(b, w))
    lose = sum(y < x for x, y in zip(b, w))
    n = max(len(common), 1)
    return sum(b) / n, sum(w) / n, win, lose, sign_test(win, lose)


def levels(text):
    """«16» или «9-16» -> [уровни]."""
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def _knobs(items):
    return {k: json.loads(v) for k, v in (x.split("=", 1) for x in items)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level", required=True, help="уровень или a-b")
    ap.add_argument("--seeds", required=True, help="a:b")
    ap.add_argument("--base", default="", help="ручки базы: k=v,k=v")
    ap.add_argument("--know", action="store_true", help="ещё и знание без поведения (asi/probe.py)")
    ap.add_argument("knobs", nargs="+", help="ручки нового варианта, k=v")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    cfg = json.loads(CONFIG.read_text())["config"]
    base = dict(cfg, **_knobs([x for x in a.base.split(",") if x]))
    new = dict(base, **_knobs(a.knobs))
    worlds = [(lv, s) for lv in levels(a.level) for s in range(lo, hi)]
    old, got = grasp(base, worlds, a.know), grasp(new, worlds, a.know)
    flat = (lambda d: {k: v[0] for k, v in d.items()}) if a.know else (lambda d: d)
    n, b, w, win, lose, p = paired(flat(old), flat(got))
    print(f"уровень {a.level}, миров {n}: база {b}, новый {w}; новый выиграл {win}, проиграл {lose}; p = {p:.3f}")
    for i, t in enumerate(KNOW_AT if a.know else ()):
        kb, kw, kwin, klose, kp = paired_know(old, got, i)
        print(f"  знание к шагу {t}: база {kb:.3f}, новый {kw:.3f}; выше {kwin}, ниже {klose}; p = {kp:.3g}")
    for lv in levels(a.level) if "-" in a.level else ():
        one_b = {k: v for k, v in old.items() if k[0] == lv}
        one_w = {k: v for k, v in got.items() if k[0] == lv}
        one = paired(flat(one_b), flat(one_w))
        tail = ""
        for i, t in enumerate(KNOW_AT if a.know else ()):
            kb, kw, kwin, klose, kp = paired_know(one_b, one_w, i)
            tail += f"; знание к {t}: {kb:.3f} → {kw:.3f} (+{kwin} −{klose}, p = {kp:.2g})"
        print(f"  уровень {lv}: база {one[1]}, новый {one[2]}; +{one[3]} −{one[4]}{tail}")


if __name__ == "__main__":
    main()
