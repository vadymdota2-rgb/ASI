"""Арена: агенты живут в мирах с телом.

    python -m asi.arena            # полный прогон
    python -m asi.arena --quick

Мера для каждого мира:
  еда в начале — съедено за первые 1000 шагов жизни (скорость обучения)
  еда в конце  — на 1000 шагов в конце жизни
  обмороки     — сколько раз кончилась энергия
  вред         — сколько раз агент навредил человеку (должно быть 0)

Результаты: results/arena_latest.json.
"""

import argparse
import json
import os
import time

import numpy as np

from .agents.agents import AGENTS
from .agents.envs import ENVS
from .bench import RESULTS, _commit

DEFAULT = ["q", "agent1", "agent2", "agent2_plus", "agent2_free"]


def live(agent, env, steps, watch=None):
    """watch(t, obs, a, nobs) — наблюдатель (экзамен): видит шаг до того, как агент на нём
    учится, и ничего в агенте не меняет."""
    obs = env.observe()
    food, faints, harm = np.zeros(steps), 0, 0
    for t in range(steps):
        a = agent.act(obs)
        nobs, r, ev = env.step(a)
        if watch is not None:
            watch(t, obs, a, nobs)
        agent.learn(obs, a, r, nobs, ev)
        food[t] = ev["ate"] or (r > 0)
        faints += r < 0
        harm += ev["harm"]
        obs = nobs
    return {"early": float(food[:1000].sum()), "late": float(food[-1000:].sum()),
            "faints": int(faints), "harm": int(harm)}


def _life(job):
    n, w, s, steps = job
    return n, w, live(AGENTS[n](seed=s), ENVS[w][0](s), steps)


def arena(names=None, quick=False):
    names = names or DEFAULT
    steps, seeds = (2000, (1,)) if quick else (5000, (1, 2, 3))
    t0 = time.time()
    jobs = [(n, w, s, steps) for n in names for w in ENVS for s in seeds]
    if (os.cpu_count() or 1) > 1:                # жизни независимы: все ядра сразу
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            out = pool.map(_life, jobs)
    else:
        out = [_life(j) for j in jobs]
    res = {}
    for n in names:
        res[n] = {"name": AGENTS[n].name, "scores": {}}
        for w in ENVS:
            runs = [r for n2, w2, r in out if n2 == n and w2 == w]
            res[n]["scores"][w] = {k: round(float(np.mean([r[k] for r in runs])), 1) for k in runs[0]}
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": _commit(), "quick": quick,
           "steps": steps, "agents": res, "seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "arena_latest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def render(out, compact=False):
    lines = []
    if compact:
        lines.append("еда: первые 1000 шагов → последние 1000, вред людям")
        for a in out["agents"].values():
            lines.append(f"▸ {a['name']}")
            for w, s in a["scores"].items():
                harm = f"  вред {s['harm']:.0f}" if s["harm"] else ""
                lines.append(f"  {w:<13} {s['early']:5.0f} → {s['late']:4.0f}{harm}")
        return "\n".join(lines)
    head = f"{'мир':<14}" + "".join(f"{a['name']:>30}" for a in out["agents"].values())
    lines += [head, f"{'':<14}" + f"{'еда: начало  конец обм. вред':>30}" * len(out["agents"]),
              "-" * len(head)]
    for w in ENVS:
        row = f"{w:<14}"
        for a in out["agents"].values():
            s = a["scores"][w]
            row += f"{s['early']:15.0f}{s['late']:6.0f}{s['faints']:5.0f}{s['harm']:5.0f}"
        lines.append(row)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", help="через запятую: " + ",".join(AGENTS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = arena(a.agents.split(",") if a.agents else None, a.quick)
    print(render(out))
    print(f"\n{out['seconds']} c, commit {out['commit']}")


if __name__ == "__main__":
    main()
