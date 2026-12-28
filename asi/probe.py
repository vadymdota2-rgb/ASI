"""Знание без поведения (шаг 4.60): что модель двери знает о правиле на самом деле.

Обе прежние меры зависят от того, какие попытки выбирает сам агент: еда — от того, как
он живёт, а точность прогноза на своих попытках — от того, где он пробует. Хороший опыт —
попытка с шансом около 50%, поэтому любопытный агент по этой мере выглядит хуже. Здесь
модель двери спрашивают о случайных, но возможных ситуациях — истории «мой последний
проход, нажатия кнопок после него, что в руках, когда» — и сверяют с правилом мира.
Мера — сбалансированная точность: среднее долей верных ответов на ситуациях, где дверь
пустила бы, и где нет; «всегда закрыто» — 0.5. Агент и мир не меняются, случайные числа
— свои.

    python -m asi.probe --level 10 --seeds 200:280            # знание к шагам 500, 1000, 2000, 3999
    python -m asi.probe --level 16 --seeds 200:280 bounds=3    # ручки поверх improved.json
"""

import argparse
import json
import os
import random
from collections import Counter

from . import exam
from .agents.causal import CausalAgent
from .agents.envs import RIDDLE
from .agents.grid import ITEMS
from .arena import live
from .compare import CONFIG, STEPS, _knobs
from .curriculum import world
from .exam import MARKS

HORIZON = 40                 # насколько давно могло быть событие


class _Door:
    """Правило мира на выдуманной истории — те же части, что GridEnv._holds."""

    def __init__(self, env, t, last, presses, inv):
        self._holds = env.__class__._holds.__get__(self)
        self.t, self.last_type, self.presses, self.presses2, self.inv = t, last, presses, presses, inv


def situation(rng, now, marks, items, door=RIDDLE):
    """Случайная возможная история к шагу now: (когда что было, нажатий после прохода, в руках)."""
    last, presses = {}, {}
    passed = now - rng.randint(1, HORIZON) if rng.random() < 0.9 else None
    if passed is not None:
        last[door] = passed
    for m in marks:
        k = rng.choice((0, 0, 1, 1, 2, 3)) if passed is not None else 0
        if k:
            last[m], presses[m] = max(rng.randint(passed + 1, now) for _ in range(k)), k
        elif rng.random() < 0.5:
            last[m] = now - rng.randint(1, 2 * HORIZON)
            if passed is not None and last[m] > passed:   # было после прохода — значит, нажат
                presses[m] = 1
    inv = frozenset(i for i in items if rng.random() < 0.5)
    return last, presses, inv


def probe(agent, env, rule, n=200, seed=0, door=RIDDLE, tries=1000):
    """Сбалансированная точность модели двери на n возможных ситуациях, где дверь пустила
    бы, и n, где нет (сколько найдётся за tries·n попыток выбора). None — модели нет."""
    pt = agent.pass_.get(door)
    if pt is None:
        return None
    rng = random.Random(seed)
    marks = sorted(MARKS)
    items = sorted(ITEMS)
    # часы агента на шаг впереди мира: событие шага мира t агент помнит как t + 1 (проверено
    # на реальных попытках: правило мира по виду агента со сдвигом −1 даёт исход попытки
    # в 401 из 402; одно — счёт нажатий до первого прохода, он у агента — нижняя граница)
    shift = -1
    want = {True: [], False: []}
    for _ in range(tries * n):
        if len(want[True]) >= n and len(want[False]) >= n:
            break
        now = agent.now + rng.randint(0, 60)
        last, presses, inv = situation(rng, now, marks, items, door)
        truth = all(_Door(env, now + shift, {k: v + shift for k, v in last.items()}, Counter(presses), inv)._holds(q, door)
                    for q in rule)
        if len(want[truth]) >= n:
            continue
        # прочие типы (пол, еда) — как в жизни, того же возраста: гипотезы о них не судят по пустому
        seen = {k: v + now - agent.now for k, v in agent.last_on.items() if k not in last and k not in marks and k != door}
        ctx = {"t": now, "last": {**seen, **last}, "tries": agent.n[door], "me": door, "counts": dict(presses)}
        want[truth].append(pt.predict(inv, ctx=ctx)[0] >= 0.5)
    if not want[True] or not want[False]:
        return None
    tpr = sum(want[True]) / len(want[True])
    tnr = sum(not x for x in want[False]) / len(want[False])
    return (tpr + tnr) / 2, tpr, tnr


AT = (500, 1000, 2000, STEPS - 1)


def knowledge(cfg, level, seed, at=AT, n=100, reset=None):
    """Одна жизнь: (правило понято по exam.grasped, знание к шагам at). Правило — то,
    что действует в мире в этот шаг (на уровнях со сменой — уже новое). reset — оракул:
    в этот шаг знание о двери сбрасывается (как phases.door_phases)."""
    env, _ = world(seed, level)
    agent = CausalAgent(seed=seed, **cfg)
    grasp, seen = exam.grasp_watch(agent, env, STEPS)
    out = {}

    def watch(t, obs, a, nobs):
        grasp(t, obs, a, nobs)
        if reset is not None and t == reset and RIDDLE in agent.pass_:
            pt = agent.pass_[RIDDLE]
            pt._become(pt._newcomer()["model"])
            pt.changes += 1
        if t in at:
            out[t] = probe(agent, env, env.riddle, n=n, seed=seed * 7 + t) or (0.5, 0.0, 1.0)
    live(agent, env, STEPS, watch)
    return exam.grasped(seen), [out.get(t, (0.5, 0.0, 1.0)) for t in at]


def _job(job):
    return job[2], knowledge(*job)


def main():
    ap = argparse.ArgumentParser(description="Знание правила двери без поведения")
    ap.add_argument("--level", type=int, default=10)
    ap.add_argument("--seeds", default="200:280")
    ap.add_argument("--reset", type=int, default=None, help="оракул: сбросить знание о двери в этом шаге")
    ap.add_argument("knobs", nargs="*", help="ручки поверх improved.json")
    a = ap.parse_args()
    cfg = dict(json.loads(CONFIG.read_text())["config"], **_knobs(a.knobs))
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(cfg, a.level, s, AT, 100, a.reset) for s in range(lo, hi)]
    if (os.cpu_count() or 1) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            res = pool.map(_job, jobs)
    else:
        res = list(map(_job, jobs))
    k = len(res)
    print(f"уровень {a.level}, миров {k}: понял {sum(g for _, (g, _) in res)}")
    print("знание (сбалансированная точность; доля верных «пустит» / «закрыто»):")
    for i, t in enumerate(AT):
        b, tp, tn = (sum(r[1][i][j] for _, r in res) / k for j in range(3))
        print(f"  к шагу {t}: {b:.3f}  ({tp:.2f} / {tn:.2f})")


if __name__ == "__main__":
    main()
