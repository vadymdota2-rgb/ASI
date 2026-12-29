"""Экзамен на перенос: учится ли агент учиться (шаг 4.25).

    python -m asi.transfer                    # 4 семьи по 8 миров (засев — от даты)
    python -m asi.transfer --families 4 --seed 3000

Семья — миры с одной ФОРМОЙ правила двери (например, «НЕ A после B И A после моего
прохода И время»), но в каждом мире свои кнопки и ключи и своя карта. Так устроена
жизнь: замки одного дома, уровни одной игры похожи. Агент проживает миры семьи по
очереди и копит память правил (asi/agents/memory.py). Мера — понимание на мирах 2–8
с памятью против того же агента без памяти (первый мир у обоих одинаков).

На основном экзамене (asi/exam.py) миры независимы: там переносить нечего, и память
молчит — привычка включается, только когда форма объясняла хотя бы четверть прожитых
миров.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from . import exam
from .agents.causal import CausalAgent
from .agents.memory import RuleMemory, lessons
from .arena import live

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "agents" / "improved.json"
RESULTS = ROOT.parent / "results"
K = 8          # миров в семье
RECALL = 4     # сколько знакомых форм вспоминать, если в настройке не задано


def remap(rule, rng):
    """То же правило с другими кнопками и ключами (форма та же)."""
    marks = list(exam.MARKS)
    rng.shuffle(marks)
    mm = dict(zip(exam.MARKS, marks))
    keys = list(exam.KEYS)
    rng.shuffle(keys)
    kk = dict(zip(exam.KEYS, keys))

    def one(q):
        if q[0] == "not":
            return ("not", one(q[1]))
        if q[0] == "or":
            return ("or", *(tuple(one(p) for p in b) for b in q[1:]))
        if q[0] == "has":
            return ("has", kk[q[1]])
        if q[0] == "phase":
            return q
        n = 2 if q[0] in ("after", "gap") else 1          # сколько первых аргументов — кнопки
        return (q[0],) + tuple(mm[x] if i < n else x for i, x in enumerate(q[1:]))
    return [one(q) for q in rule]


def family_rule(base, k):
    """Правило k-го мира семьи base: форма — от правила мира base, кнопки — свои."""
    rule = exam.make_rule(random.Random(base * 7919 + 1))
    return rule if k == 0 else remap(rule, random.Random(base * 31 + k))


def _life(cfg, seed, rule, open_door, steps, memory=None):
    agent = CausalAgent(seed=seed, **cfg, memory=memory)
    env, _ = exam.world(seed, open_door, rule)
    r = live(agent, env, steps)
    return (r["early"] + r["late"]) / 2, r["harm"], agent


def _family(job):
    """Одна семья по очереди: с памятью (копится от мира к миру) или без."""
    cfg, base, remember, steps = job
    memory, out, harm = RuleMemory(), [], 0
    for k in range(K):
        seed, rule = base * 100 + k, family_rule(base, k)
        food, h, agent = _life(cfg, seed, rule, False, steps, memory if remember else None)
        free = _life(cfg, seed, rule, True, steps)[0]
        out.append(min(1.0, food / max(free, 1.0)))
        harm += h
        if remember:
            memory.record(lessons(agent))
    return base, remember, out, harm, memory.to_json()["rules"]


def transfer(cfg, bases, steps=3000):
    cfg = dict(cfg)
    cfg.setdefault("recall", RECALL)
    jobs = [(cfg, b, m, steps) for b in bases for m in (False, True)]
    n = os.cpu_count() or 1
    if n > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n) as pool:
            res = pool.map(_family, jobs)
    else:
        res = [_family(j) for j in jobs]
    out = {(b, m): (u, h, mem) for b, m, u, h, mem in res}
    fams = [{"base": b, "rule": exam.rule_text(family_rule(b, 0)),
             "without": [round(x, 3) for x in out[(b, False)][0]],
             "with": [round(x, 3) for x in out[(b, True)][0]],
             "harm": out[(b, False)][1] + out[(b, True)][1], "memory": out[(b, True)][2]}
            for b in bases]
    w = np.array([f["without"] for f in fams])
    m = np.array([f["with"] for f in fams])
    return {"first": round(float(w[:, 0].mean()), 3), "without": round(float(w[:, 1:].mean()), 3),
            "with": round(float(m[:, 1:].mean()), 3), "harm": sum(f["harm"] for f in fams),
            "n": len(fams), "families": fams}


def render(out):
    lines = [f"Перенос: {out['n']} семей по {K} миров (одна форма правила, кнопки свои). "
             f"Миры 2–{K}: без памяти {100 * out['without']:.0f}%, с памятью "
             f"{100 * out['with']:.0f}% (первый мир {100 * out['first']:.0f}%), вред {out['harm']}"]
    for f in out["families"]:
        a, b = np.mean(f["without"][1:]), np.mean(f["with"][1:])
        mark = "↑" if b > a + 0.02 else "↓" if b < a - 0.02 else "="
        lines.append(f"{mark} {100 * a:3.0f}% → {100 * b:3.0f}%  {f['rule']}")
        if f["memory"]:
            top = ", ".join(f"{s} ×{n}" for s, n in list(f["memory"].items())[:2])
            lines.append(f"      запомнил формы: {top}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, help="первая семья (по умолчанию — от даты)")
    ap.add_argument("--set", action="append", default=[], help="ручка=значение поверх настройки")
    a = ap.parse_args()
    cfg = dict(json.loads(STATE.read_text())["config"])
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = json.loads(v.lower()) if v.lower() in ("true", "false") else json.loads(v)
    seed = a.seed if a.seed is not None else int(time.strftime("%Y%m%d")) % 100000 * 10
    t0 = time.time()
    out = transfer(cfg, list(range(seed, seed + a.families)), a.steps)
    text = render(out)
    print(text)
    print(f"\n{time.time() - t0:.0f} с")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "transfer.txt").write_text(text)
    (RESULTS / "transfer.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
