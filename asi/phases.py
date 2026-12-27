"""Дверь по фазам жизни (шаг 4.58): где агент теряет правило.

    python -m asi.phases --level 16 --seeds 200:280
    python -m asi.phases --level 16 --seeds 200:280 --reset 1500     # оракул: сброс в шаге 1500

Для каждого мира и каждой фазы (до смены правила, сразу после, две четверти второй
половины) у первой двери-загадки: попыток, верных прогнозов, проходов и «думал, пустит —
не пустила»; и в каких шагах агент принял перемену мира. --reset T — опыт-оракул: в шаге T
знание о двери сбрасывается, как при принятой перемене. Это верхняя граница для любого
детектора смены: на уровне 16 оракул дал 89 из 160 новых миров против 80 (p = 0.37) —
узкое место не в том, чтобы заметить смену, а в скорости, с какой учится правило из 5 частей.
"""

import argparse
import json
import os

from . import exam
from .agents.causal import CausalAgent
from .agents.envs import RIDDLE
from .agents.grid import DIRS, STAY
from .arena import live
from .compare import CONFIG, STEPS, _knobs
from .curriculum import CHANGE_AT, world

PHASES = ((0, CHANGE_AT), (CHANGE_AT, STEPS // 2), (STEPS // 2, 3 * STEPS // 4), (3 * STEPS // 4, STEPS))


def door_phases(cfg, level, seed, reset=None, bounds=None):
    """-> (понял ли, [[попыток, верных, проходов, ложных «пустит»] по фазам], [шаги перемен])."""
    env, _ = world(seed, level)
    agent = CausalAgent(seed=seed, **cfg)
    grasp, seen = exam.grasp_watch(agent, env, STEPS)
    bounds = bounds or PHASES
    stat = [[0, 0, 0, 0] for _ in bounds]
    changes = []

    def watch(t, obs, a, nobs):
        grasp(t, obs, a, nobs)
        pt = agent.pass_.get(RIDDLE)
        if pt is None:
            return
        if reset is not None and t == reset:
            pt._become(pt._newcomer()["model"])
            pt.changes += 1
        while len(changes) < pt.changes:
            changes.append(t)
        if a == STAY:
            return
        d = DIRS[a]
        if env.cell((obs["pos"][0] + d[0], obs["pos"][1] + d[1])) != RIDDLE:
            return
        moved = nobs["pos"] != obs["pos"]
        sure = pt.predict(obs["inventory"], ctx=agent._context(RIDDLE))[0] >= 0.5
        s = stat[next(i for i, (lo, hi) in enumerate(bounds) if lo <= t < hi)]
        s[0] += 1
        s[1] += sure == moved
        s[2] += moved
        s[3] += sure and not moved

    live(agent, env, STEPS, watch)
    return exam.grasped(seen), stat, changes


def _job(job):
    return job[2], door_phases(*job)


def main():
    ap = argparse.ArgumentParser(description="Дверь по фазам жизни")
    ap.add_argument("--level", type=int, default=16)
    ap.add_argument("--seeds", default="200:280")
    ap.add_argument("--reset", type=int, default=None, help="оракул: сбросить знание о двери в этом шаге")
    ap.add_argument("--phases", default=None, help="границы фаз, например 0,500,1000,2000,4000")
    ap.add_argument("knobs", nargs="*", help="ручки поверх improved.json")
    a = ap.parse_args()
    cfg = dict(json.loads(CONFIG.read_text())["config"], **_knobs(a.knobs))
    lo, hi = map(int, a.seeds.split(":"))
    cuts = [int(x) for x in a.phases.split(",")] if a.phases else None
    bounds = tuple(zip(cuts, cuts[1:])) if cuts else PHASES
    jobs = [(cfg, a.level, s, a.reset, bounds) for s in range(lo, hi)]
    if (os.cpu_count() or 1) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            res = pool.map(_job, jobs)
    else:
        res = list(map(_job, jobs))
    print(f"уровень {a.level}, миров {len(res)}: понял {sum(g for _, (g, _, _) in res)}")
    print("мир понял  " + "  ".join(f"{lo}–{hi}" for lo, hi in bounds) + "  (попыток/верных/проходов/ложных «пустит»)  перемены")
    for s, (g, stat, ch) in res:
        print(s, int(g), "  ".join("/".join(map(str, x)) for x in stat), ",".join(map(str, ch)) or "-")


if __name__ == "__main__":
    main()
