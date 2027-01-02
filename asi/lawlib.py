"""Сборка библиотеки законов (шаг 6.9): жизни на прежних наборах законов -> что понял агент.

    python -m asi.lawlib live --sets 6.1,6.2,...,6.8 --seeds 9000:9160 --out records.json
    python -m asi.lawlib join records.json [--without 6.8] --out asi/agents/laws.json

Каждая жизнь — мир general с законом набора; после жизни записывается laws.found(agent):
формы законов, что агент понял сам (ритуал двери с точным равенством, дверь по нему пускает).
Засевы — только виденные: решающие засевы новых наборов в библиотеку не попадают.
"""

import argparse
import json
import os
from pathlib import Path

from . import general
from .agents import laws as LW
from .agents.causal import CausalAgent
from .arena import live

SETS = {"6.1": general.NEW, "6.2": general.HELDOUT, "6.3": general.HELDOUT63, "6.4": general.HELDOUT64,
        "6.5": general.HELDOUT65, "6.6": general.HELDOUT66, "6.7": general.HELDOUT67, "6.8": general.HELDOUT68}


def _one(job):
    cfg, name, seed = job
    kind, rule, _ = general.rules(seed, SETS[name])
    agent = CausalAgent(seed=seed, **cfg)
    live(agent, general.world(seed, rule), general.STEPS)
    return {"set": name, "seed": seed, "kind": kind, "found": [[[list(c), v] for c, v in f] for f in LW.found(agent)]}


def lives(cfg, sets, seeds):
    jobs = [(cfg, name, s) for name in sets for s in seeds]
    if (os.cpu_count() or 1) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            return pool.map(_one, jobs)
    return [_one(j) for j in jobs]


def join(records, without=()):
    lib = LW.LawLibrary()
    for r in records:
        if r["set"] not in without:
            lib.record([tuple((tuple(c), v) for c, v in f) for f in r["found"]])
    return lib


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("live")
    a1.add_argument("--sets", default=",".join(SETS))
    a1.add_argument("--seeds", default="9000:9160")
    a1.add_argument("--out", required=True)
    a1.add_argument("knobs", nargs="*")
    a2 = sub.add_parser("join")
    a2.add_argument("records")
    a2.add_argument("--without", default="")
    a2.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "live":
        cfg = json.loads(general.CONFIG.read_text())["config"]
        for kv in a.knobs:
            k, v = kv.split("=", 1)
            cfg[k] = json.loads(v)
        lo, hi = map(int, a.seeds.split(":"))
        recs = lives(cfg, a.sets.split(","), range(lo, hi))
        Path(a.out).write_text(json.dumps(recs, ensure_ascii=False) + "\n", encoding="utf-8")
        print(len(recs), "жизней;", sum(bool(r["found"]) for r in recs), "с понятым законом")
    else:
        recs = json.loads(Path(a.records).read_text(encoding="utf-8"))
        lib = join(recs, set(filter(None, a.without.split(","))))
        Path(a.out).write_text(json.dumps(lib.to_json(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(lib.lives, "жизней:", dict(lib.laws.most_common(12)))


if __name__ == "__main__":
    main()
