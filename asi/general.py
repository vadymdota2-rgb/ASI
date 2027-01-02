"""Общность: законы вне языка агента (шаг 6.1).

    python -m asi.general --seeds 4000:4160            # пары миров: новый закон / контроль
    python -m asi.general --seeds 4000:4040 fetch=0    # ручки поверх improved.json

Язык гипотез агента (asi/agents/hypotheses.py) повторяет язык, на котором генератор
собирает правила дверей (asi/exam.py): «X после Y», «не дальше N шагов», «счёт», «несу
ключ»… Новые виды частей («промежуток», «переключатель») в него добавлялись руками. Значит,
рост на учебном плане мерит, как агент учит законы, которые я заранее ему описал, а не то,
насколько общий у него способ учиться.

Здесь двери подчиняются законам, которых в языке агента нет (только в мире,
GridEnv._holds): «X нажата больше раз, чем Y», «X и Y вместе не меньше 3 раз», «нажато не
меньше 2 разных кнопок», «X и Y нажаты поровну». Код агента тот же. Мир — пара: у
двери новый закон и одна обычная часть; в контрольном мире того же засева — та же обычная
часть и вторая обычная. Мера — как в asi/probe.py: «понял» и знание (сбалансированная
точность на возможных ситуациях) к шагам 500–3999. Разрыв «контроль − новый» — сколько
способности учиться держится на языке, который я ему дал.
"""

import argparse
import json
import os
import random
from collections import defaultdict

from . import exam
from .agents.causal import CausalAgent
from .arena import live
from .compare import CONFIG, STEPS, _knobs
from .curriculum import ALL, feasible
from .probe import AT, probe

NEW = ("more", "sum", "distinct", "same")
# отложенный набор (шаг 6.2): записан до разработки «arith» и при ней не использовался
HELDOUT = ("more2", "cover", "total", "near1")
# отложенный набор шага 6.3 (записан до разработки «aim»)
HELDOUT63 = ("same3", "double", "sumeq", "apart2")
# отложенный набор шага 6.4 (записан до разработки «vary»)
HELDOUT64 = ("onemore", "pair2", "balance", "within1")
# отложенный набор шага 6.5 (записан до разработки)
HELDOUT65 = ("twoone", "chain", "halfsum", "eqnot")
# отложенный набор шага 6.6 (записан до разработки)
HELDOUT66 = ("minus1", "sum3", "eqpair", "diff2")
# отложенный набор шага 6.7 (записан до разработки)
HELDOUT67 = ("diff3", "trisum", "twomore", "eqthree")
# отложенный набор шага 6.8 (записан до разработки)
HELDOUT68 = ("diff4", "sumz", "twoeq", "dbl2")
HELDOUT69 = ("diff5", "sumy4", "dbl4", "twoeq4")   # шаг 6.9: записан до разработки
HELDOUT610 = ("pair13", "dblinc", "eqtwo", "gap22")   # шаг 6.10: записан до разработки
NAMES = {"more": "больше, чем", "sum": "сумма нажатий", "distinct": "разные кнопки",
         "same": "поровну", "more2": "больше на 2", "cover": "не меньше суммы двух",
         "total": "всего не меньше 4", "near1": "разница ровно 1", "same3": "три поровну",
         "double": "вдвое больше", "sumeq": "X + Y = Z", "apart2": "разница не меньше 2",
         "onemore": "на одну больше", "pair2": "поровну, по 2", "balance": "X + Y = Z + 1",
         "within1": "почти поровну", "twoone": "X = 2·Y + 1", "chain": "X = Y + 1 = Z + 2",
         "halfsum": "X + Y = 2·Z", "eqnot": "поровну, Z ни разу", "minus1": "2·Y = X + 1",
         "sum3": "X + Y = Z + 2", "eqpair": "X = Y, Z = X + 2", "diff2": "X = Y + 2",
         "diff3": "X = Y + 3", "trisum": "X = Y + Z + 1", "twomore": "2·X = Y + 2", "eqthree": "X = Y, Z = Y + 1",
         "diff4": "X = Y + 4", "sumz": "X + Y = Z + 3", "twoeq": "X = Y, Z = X + 3", "dbl2": "2·X = Y + 3",
         "diff5": "X = Y + 5", "sumy4": "X + Y = Z + 4", "dbl4": "2·X = Y + 4", "twoeq4": "X = Y, Z = X + 4",
         "pair13": "X = Y + 1, Z = Y + 3", "dblinc": "Y = 2·X, Z = X + 1", "eqtwo": "X = Y, Z = 2·X",
         "gap22": "X = Y + 2, Z = X + 2"}
PARTNER = ("order", "after", "within", "phase", "count")   # обычная часть при новом законе
LONG = {"diff4": 7, "twoeq": 7, "diff5": 8, "twoeq4": 8, "sumy4": 7,
        "pair13": 8, "dblinc": 7, "gap22": 10}   # шаги 6.8–6.10: законам, что требуют 6–9 нажатий, — проверка выполнимости дольше
PROBE_MOST = 6      # шаг 6.8: в пробе знания — до 6 нажатий кнопки (законы с «+ 3», «+ 4»)


def new_part(rng, kind):
    if kind in ("cover", "same3", "sumeq", "balance", "chain", "halfsum", "eqnot", "sum3", "eqpair", "trisum", "eqthree", "sumz", "twoeq", "sumy4", "twoeq4", "pair13", "dblinc", "eqtwo", "gap22"):   # три разные кнопки
        x, y, z = rng.sample(exam.MARKS, 3)
        return (kind, x, y, z)
    x, y = rng.sample(exam.MARKS, 2)             # (засев расходуется как в шаге 6.1)
    return {"more": ("more", x, y), "sum": ("sum", x, y, 3), "distinct": ("distinct", 2),
            "same": ("same", x, y), "more2": ("more2", x, y),
            "total": ("total", 4), "double": ("double", x, y), "apart2": ("apart2", x, y),
            "onemore": ("onemore", x, y), "pair2": ("pair2", x, y), "within1": ("within1", x, y),
            "twoone": ("twoone", x, y), "minus1": ("minus1", x, y), "diff2": ("diff2", x, y),
            "diff3": ("diff3", x, y), "twomore": ("twomore", x, y),
            "diff4": ("diff4", x, y), "dbl2": ("dbl2", x, y), "near1": ("near1", x, y),
            "diff5": ("diff5", x, y), "dbl4": ("dbl4", x, y)}[kind]




def rules(seed, laws=NEW):
    """Засев -> (вид нового закона, правило с ним, контрольное правило). Вид — по кругу,
    чтобы видов было поровну; обычная часть у обоих правил одна и та же. laws — набор
    законов (NEW — шаг 6.1; HELDOUT — отложенный, шаг 6.2)."""
    rng = random.Random(seed * 15485863 + 11)
    kind = laws[seed % len(laws)]
    for _ in range(1000):
        base = exam.make_rule(rng, 1, PARTNER)
        new = base + [new_part(rng, kind)]
        other = [k for k in ALL if k != exam.part_kind(base[0])]
        ctrl = base + exam.make_rule(rng, 1, other)
        if exam.part_kind(ctrl[1]) == "after" and exam.part_kind(base[0]) == "after":
            continue
        if feasible(new, tries=LONG.get(kind, 5)) and feasible(ctrl) and ctrl[0] != ctrl[1]:
            return kind, new, ctrl
    raise ValueError(f"засев {seed}: выполнимой пары не нашлось")


def world(seed, rule, n=14):
    """Мир-загадка exam.world с этим правилом (карта и прочее — как у засева)."""
    return exam.world(seed, rule=rule, n=n)[0]


def life(cfg, seed, rule, steps=STEPS, at=AT, n=100):
    """Одна жизнь: (понял, [знание к шагам at])."""
    env = world(seed, rule)
    agent = CausalAgent(seed=seed, **cfg)
    grasp, seen = exam.grasp_watch(agent, env, steps)
    out = {}

    def watch(t, obs, a, nobs):
        grasp(t, obs, a, nobs)
        if t in at:
            got = probe(agent, env, env.riddle, n=n, seed=seed * 7 + t, most=PROBE_MOST)
            out[t] = got[0] if got else 0.5
    live(agent, env, steps, watch)
    return exam.grasped(seen), [out.get(t, 0.5) for t in at], list(seen)


def _job(job):
    cfg, seed, laws = (*job, NEW)[:3]
    kind, new, ctrl = rules(seed, laws)
    return seed, kind, life(cfg, seed, new), life(cfg, seed, ctrl), exam.rule_text(new)


def run(cfg, seeds, laws=NEW):
    if (os.cpu_count() or 1) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            return pool.map(_job, [(cfg, s, laws) for s in seeds])
    return [_job((cfg, s, laws)) for s in seeds]


def report(res):
    lines = []
    groups = defaultdict(list)
    for r in res:
        groups[r[1]].append(r)
        groups["все"].append(r)
    for kind in (*NEW, *HELDOUT, *HELDOUT63, *HELDOUT64, *HELDOUT65, *HELDOUT66, *HELDOUT67, *HELDOUT68, *HELDOUT69, *HELDOUT610, "все"):
        g = groups.get(kind)
        if not g:
            continue
        k = len(g)
        gn, gc = sum(r[2][0] for r in g), sum(r[3][0] for r in g)
        kn = [sum(r[2][1][i] for r in g) / k for i in range(len(AT))]
        kc = [sum(r[3][1][i] for r in g) / k for i in range(len(AT))]
        pn = sum(r[2][2][2] for r in g) / k
        pc = sum(r[3][2][2] for r in g) / k
        lines.append(f"{NAMES.get(kind, kind):20s} миров {k:3d}: понял {gn:3d} против {gc:3d} (контроль); "
                     f"знание к концу {kn[-1]:.3f} против {kc[-1]:.3f}; к 1000 {kn[1]:.3f} против {kc[1]:.3f}; "
                     f"проходов во 2-й половине {pn:.1f} против {pc:.1f}")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Общность: законы вне языка агента (шаг 6.1)")
    ap.add_argument("--seeds", default="4000:4040")
    ap.add_argument("--out", help="сохранить жизни в JSON")
    ap.add_argument("--heldout", action="store_true", help="отложенный набор законов (шаг 6.2)")
    ap.add_argument("--heldout63", action="store_true", help="отложенный набор законов (шаг 6.3)")
    ap.add_argument("--heldout64", action="store_true", help="отложенный набор законов (шаг 6.4)")
    ap.add_argument("--heldout65", action="store_true", help="отложенный набор законов (шаг 6.5)")
    ap.add_argument("--heldout66", action="store_true", help="отложенный набор законов (шаг 6.6)")
    ap.add_argument("--heldout67", action="store_true", help="отложенный набор законов (шаг 6.7)")
    ap.add_argument("--heldout68", action="store_true", help="отложенный набор законов (шаг 6.8)")
    ap.add_argument("--heldout69", action="store_true", help="отложенный набор законов (шаг 6.9)")
    ap.add_argument("--heldout610", action="store_true", help="отложенный набор законов (шаг 6.10)")
    ap.add_argument("knobs", nargs="*", help="ручки поверх improved.json")
    a = ap.parse_args()
    cfg = dict(json.loads(CONFIG.read_text())["config"], **_knobs(a.knobs))
    lo, hi = map(int, a.seeds.split(":"))
    laws = HELDOUT610 if a.heldout610 else HELDOUT69 if a.heldout69 else HELDOUT68 if a.heldout68 else HELDOUT67 if a.heldout67 else HELDOUT66 if a.heldout66 else HELDOUT65 if a.heldout65 else HELDOUT64 if a.heldout64 else HELDOUT63 if a.heldout63 else HELDOUT if a.heldout else NEW
    res = run(cfg, range(lo, hi), laws)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, ensure_ascii=False)
    print("\n".join(report(res)))


if __name__ == "__main__":
    main()
