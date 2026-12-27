"""Парное сравнение двух настроек агента на одних и тех же мирах (шаг 4.56).

    python -m asi.compare --level 16 --seeds 360:520 general=true
    python -m asi.compare --level 15 --seeds 200:280 --base recent=0 recent=20
    python -m asi.compare --level 14 --seeds 200:240 --base recent=0,design=false design=true

Каждая жизнь — «понял правило или нет» (exam.grasped). Сумма на 80 мирах колеблется на ±5
от одного выбора миров: так шаг 4.55 выглядел ростом на мирах подбора и падением на новых.
Здесь считаются только миры, где исходы различаются: сколько выиграл новый, сколько
проиграл, и двусторонний знаковый критерий — вероятность такого перекоса, если разницы нет.
Настройка — improved.json, поверх неё --base (база) и ручки нового варианта.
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


def _life(job):
    cfg, level, seed = job
    env, _ = world(seed, level)
    agent = CausalAgent(seed=seed, **cfg)
    watch, seen = exam.grasp_watch(agent, env, STEPS)
    live(agent, env, STEPS, watch)
    return seed, exam.grasped(seen)


def grasp(cfg, level, seeds):
    """{мир: понял ли} для настройки cfg на мирах seeds уровня level."""
    jobs = [(cfg, level, s) for s in seeds]
    if (os.cpu_count() or 1) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            return dict(pool.map(_life, jobs))
    return dict(map(_life, jobs))


def _knobs(items):
    return {k: json.loads(v) for k, v in (x.split("=", 1) for x in items)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--seeds", required=True, help="a:b")
    ap.add_argument("--base", default="", help="ручки базы: k=v,k=v")
    ap.add_argument("knobs", nargs="+", help="ручки нового варианта, k=v")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    cfg = json.loads(CONFIG.read_text())["config"]
    base = dict(cfg, **_knobs([x for x in a.base.split(",") if x]))
    new = dict(base, **_knobs(a.knobs))
    n, b, w, win, lose, p = paired(grasp(base, a.level, range(lo, hi)), grasp(new, a.level, range(lo, hi)))
    print(f"уровень {a.level}, миров {n}: база {b}, новый {w}; новый выиграл {win}, проиграл {lose}; p = {p:.3f}")


if __name__ == "__main__":
    main()
