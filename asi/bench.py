"""Полигон: прогоняет разумы через все миры и сохраняет результаты.

    python -m asi.bench                   # все разумы, полный прогон
    python -m asi.bench --quick           # быстро, для проверки
    python -m asi.bench --learners ngram,net

Результаты пишутся в results/latest.json и дописываются в results/history.jsonl.
Мера: точность в первые 200 шагов (скорость обучения — главное),
на шагах 200–1000, в конце жизни, и биты на символ в конце (меньше — лучше).
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from .learners import LEARNERS
from .worlds import WORLDS

RESULTS = Path(__file__).resolve().parent.parent / "results"


def run(learner, world_fn, seed, steps):
    stream = world_fn(random.Random(seed))
    correct, bits = [], []
    for _ in range(steps):
        p = learner.predict()
        s = next(stream)
        correct.append(int(np.argmax(p) == s))
        bits.append(-math.log2(max(float(p[s]), 1e-12)))
        learner.update(s)
    return correct, bits


def score(learner_cls, steps=4000, seeds=(1, 2, 3)):
    windows = [(0, 200), (200, min(1000, steps)), (max(0, steps - 1000), steps)]
    res = {}
    for wname, (wfn, _, _) in WORLDS.items():
        accs = [[] for _ in windows]
        b_last = []
        for sd in seeds:
            c, b = run(learner_cls(), wfn, sd, steps)
            for i, (lo, hi) in enumerate(windows):
                accs[i].append(np.mean(c[lo:hi]))
            b_last.append(np.mean(b[-1000:]))
        a = [round(100 * float(np.mean(x)), 1) for x in accs]
        res[wname] = {"early": a[0], "mid": a[1], "late": a[2], "bits": round(float(np.mean(b_last)), 3)}
    keys = ("early", "mid", "late", "bits")
    res["среднее"] = {k: round(float(np.mean([res[w][k] for w in WORLDS])), 2) for k in keys}
    return res


def _commit():
    rev = RESULTS.parent / "REVISION"  # на VPS нет .git: деплой кладёт сюда хеш коммита
    if rev.exists():
        return rev.read_text().strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=RESULTS.parent, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


DEFAULT = ["ngram", "net", "core2", "core3"]  # остальные: --learners uniform,core,...


def bench(names=None, quick=False):
    names = names or DEFAULT
    steps, seeds = (1500, (1,)) if quick else (4000, (1, 2, 3))
    t0 = time.time()
    out = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": _commit(),
        "quick": quick,
        "learners": {n: {"name": LEARNERS[n].name, "scores": score(LEARNERS[n], steps, seeds)} for n in names},
    }
    out["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "latest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    with open(RESULTS / "history.jsonl", "a") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return out


def render(out, compact=False):
    """Текстовая таблица. compact=True — узкая версия для Telegram."""
    lines = []
    lrn = out["learners"]
    if compact:
        for key, l in lrn.items():
            lines.append(f"▸ {l['name']} ({key})")
            for w, s in l["scores"].items():
                lines.append(f"  {w:<16} {s['early']:>5.0f} → {s['late']:>4.0f}%  {s['bits']:.2f} бит")
        return "\n".join(lines)
    head = f"{'мир':<18}" + "".join(f"{l['name']:>30}" for l in lrn.values())
    lines += [head, f"{'':<18}" + f"{'0-200  200-1k  конец  бит':>30}" * len(lrn), "-" * len(head)]
    for w in list(WORLDS) + ["среднее"]:
        row = f"{w:<18}"
        for l in lrn.values():
            s = l["scores"][w]
            row += f"{s['early']:9.0f}{s['mid']:7.0f}{s['late']:7.0f}{s['bits']:7.2f}"
        lines.append(row)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learners", help="через запятую: " + ",".join(LEARNERS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = bench(a.learners.split(",") if a.learners else None, a.quick)
    print(render(out))
    print(f"\n{out['seconds']} c, commit {out['commit']}")


if __name__ == "__main__":
    main()
