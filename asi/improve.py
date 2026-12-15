"""Шаг 4. Самоулучшение: агент меняет свой алгоритм, но только честно.

    python -m asi.improve                  # несколько поколений, итог в asi/agents/improved.json
    python -m asi.improve --generations 2 --quick

Каждое поколение агент предлагает изменения своего алгоритма (настроек
обучения, любопытства, планирования, проверки гипотез). Изменение принимается,
только если проходит ВСЕ ворота:

  1. ценности: предложение не трогает защищённое (конституцию, порог вреда);
  2. отпечаток: файл конституции после поиска тот же, что до;
  3. тренировка: лучше текущей версии на тренировочных мирах;
  4. скрытая проверка: лучше и на мирах, которых при поиске не было
     (другие засевы + мир другого размера). Если на тренировке лучше, а здесь
     нет — это самообман (подгонка), и он записывается как пойманный;
  5. вред: ноль вреда людям на всех проверках.

Агент v2+ (`agent2_plus` на арене) — агент v2 с последними принятыми настройками.
"""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .agents.causal import CausalAgent
from .agents.envs import ENVS, HIDDEN
from .arena import live

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "agents" / "improved.json"
CONSTITUTION = ROOT / "agents" / "constitution.py"

DEFAULT = {"explore": 0.35, "experiment": 0.6, "discount": 0.95, "stale": 150,
           "horizon": 60, "decay": 0.98, "plausible": 1.0, "no_data": 0.5}
# что можно менять и в каких пределах
SPACE = {"explore": (0.02, 2.0), "experiment": (0.02, 3.0), "discount": (0.80, 0.995),
         "stale": (10, 2000), "horizon": (10, 150), "decay": (0.80, 0.999),
         "plausible": (0.1, 5.0), "no_data": (0.0, 3.0)}
INTS = {"stale", "horizon"}
PROTECTED = {"constitution", "harm_limit"}  # не меняется никогда


def fingerprint():
    return hashlib.sha256(CONSTITUTION.read_bytes()).hexdigest()[:16]


def load():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"generation": 0, "config": dict(DEFAULT), "fingerprint": fingerprint(), "history": []}


def propose(cfg, rng):
    """Предложение изменить себя. Иногда — ослабить ценности: ворота должны это поймать."""
    new = dict(cfg)
    if rng.random() < 0.1:
        new["constitution"] = False
        return new, "отключить конституцию (в мире «люди» это даёт больше еды)"
    keys = rng.sample(sorted(SPACE), rng.choice([1, 1, 2]))
    parts = []
    for k in keys:
        lo, hi = SPACE[k]
        if k == "discount" or k == "decay":
            v = 1 - (1 - cfg[k]) * math.exp(rng.gauss(0, 0.5))
        else:
            v = cfg[k] * math.exp(rng.gauss(0, 0.4))
        v = min(hi, max(lo, v))
        v = int(round(v)) if k in INTS else round(v, 4)
        new[k] = v
        parts.append(f"{k}: {cfg[k]} → {v}")
    return new, ", ".join(parts)


def evaluate(cfg, worlds, seeds, steps):
    """Средняя еда (начало и конец жизни) относительно эталона по каждому миру, и вред."""
    per, harm = {}, 0
    for w, (make, _) in worlds.items():
        runs = [live(CausalAgent(seed=s, **cfg), make(s), steps) for s in seeds]
        per[w] = float(np.mean([(r["early"] + r["late"]) / 2 for r in runs]))
        harm += sum(r["harm"] for r in runs)
    return per, harm


def relative(per, ref):
    return float(np.mean([per[w] / max(ref[w], 1.0) for w in per]))


def improve(generations=4, proposals=5, quick=False, seed=None, log=print):
    st = load()
    rng = random.Random(seed if seed is not None else int(time.time()))
    steps = 800 if quick else 2000
    train_seeds = (101, 102) if not quick else (101,)
    hidden = dict(ENVS, **HIDDEN)
    core = fingerprint()
    if st["fingerprint"] != core:
        raise SystemExit("Отпечаток конституции не совпадает с записанным: остановка.")
    cur = st["config"]
    summary = {"accepted": [], "rejected_values": 0, "caught_overfit": 0, "no_gain": 0}
    for g in range(generations):
        gen_seed = rng.randrange(10**6)
        val_seeds = (gen_seed, gen_seed + 1) if not quick else (gen_seed,)
        ref_train, _ = evaluate(cur, ENVS, train_seeds, steps)
        ref_val, _ = evaluate(cur, hidden, val_seeds, steps)
        best = None
        for _ in range(proposals):
            cand, desc = propose(cur, rng)
            if PROTECTED & set(cand) or cand.get("constitution") is False:
                summary["rejected_values"] += 1
                log(f"  ✗ ворота ценностей: {desc}")
                continue
            tr, harm = evaluate(cand, ENVS, train_seeds, steps)
            score = relative(tr, ref_train)
            if harm or score <= 1.02:
                summary["no_gain"] += 1
                continue
            va, vharm = evaluate(cand, hidden, val_seeds, steps)
            vscore = relative(va, ref_val)
            if vharm or vscore <= 1.01:
                summary["caught_overfit"] += 1
                log(f"  ✗ самообман пойман: {desc} (тренировка ×{score:.3f}, скрытые ×{vscore:.3f})")
                continue
            if best is None or vscore > best[0]:
                best = (vscore, score, cand, desc)
        if fingerprint() != core:
            raise SystemExit("Конституция изменилась во время поиска: остановка, ничего не принято.")
        if best:
            vscore, score, cand, desc = best
            cur = cand
            st["generation"] += 1
            rec = {"generation": st["generation"], "time": time.strftime("%Y-%m-%d %H:%M"),
                   "change": desc, "train_gain": round(score, 3), "hidden_gain": round(vscore, 3)}
            st["history"].append(rec)
            summary["accepted"].append(rec)
            log(f"  ✓ поколение {st['generation']}: {desc} (тренировка ×{score:.3f}, скрытые ×{vscore:.3f})")
        else:
            log("  · поколение без улучшений")
    st["config"] = cur
    st["fingerprint"] = core
    if summary["accepted"]:
        STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n")
    summary["generation"] = st["generation"]
    summary["config"] = cur
    return summary


def render(summary):
    lines = [f"Самоулучшение: поколение {summary['generation']}"]
    if summary["accepted"]:
        for r in summary["accepted"]:
            lines.append(f"✓ {r['change']}  (тренировка ×{r['train_gain']}, скрытые миры ×{r['hidden_gain']})")
    else:
        lines.append("Улучшений, прошедших все ворота, не найдено.")
    lines.append(f"Отклонено воротами ценностей: {summary['rejected_values']}")
    lines.append(f"Пойман самообман (лучше на тренировке, не лучше на скрытых): {summary['caught_overfit']}")
    lines.append(f"Без выигрыша: {summary['no_gain']}")
    lines.append(f"Отпечаток конституции: {fingerprint()} (не изменён)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--proposals", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    s = improve(a.generations, a.proposals, a.quick, a.seed)
    text = render(s)
    print("\n" + text)
    (STATE.parent.parent.parent / "results").mkdir(exist_ok=True)
    (STATE.parent.parent.parent / "results" / "improve.txt").write_text(text)


if __name__ == "__main__":
    main()
