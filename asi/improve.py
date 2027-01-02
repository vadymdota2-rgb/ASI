"""Шаг 4. Самоулучшение: агент меняет свой алгоритм, но только честно.

    python -m asi.improve                  # несколько поколений, итог в asi/agents/improved.json
    python -m asi.improve --generations 2 --quick

Каждое поколение агент предлагает изменения своего алгоритма: настроек
(обучение, планирование, проверка гипотез) или самой формулы решения — того,
как он складывает свои «чувства» (награда, голод, любопытство, память мест…)
в оценку каждой цели. Формулу он может переписывать: добавлять и убирать
слагаемые, перемножать чувства, менять коэффициенты. Изменение принимается,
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
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .agents.causal import CausalAgent
from .agents.formula import FEATURES, default_formula, formula_text
from .agents.envs import ENVS, HIDDEN
from .arena import live

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "agents" / "improved.json"
EXPLORED = ROOT / "agents" / "explored.json"   # сколько раз изучали каждую ручку и чувство
CONSTITUTION = ROOT / "agents" / "constitution.py"

DEFAULT = {"explore": 0.35, "experiment": 0.6, "discount": 0.95, "stale": 150,
           "horizon": 60, "decay": 0.98, "plausible": 1.0, "no_data": 0.5,
           "forget": 1.0, "surprise": 0.0, "periods": 0, "events": False,
           "compose": False, "doubt": 0, "clean": False, "commit": 0.0, "trail": False, "drop": False, "optimism": 0.0, "mix": 0.0, "hyper": 0.0, "think": 0,
           "grammar": False, "invent": False, "grow": False, "probe": 0.0, "recall": 0, "verify": 0.0, "humble": False, "tolerant": False, "firstpass": False, "sfirst": False, "alarm": 0.0, "window": 20, "judge": 0, "stuck": 0, "ways": False, "dual": False, "bypath": False, "orjoin": 0, "trust": 0, "wayjudge": 1.0, "other": 0, "tievote": False, "fetch": 0, "arith": 0, "aim": 0, "vary": 0, "virgin": 0, "calm": 0.0, "tier": 0, "onepass": False, "laws": 0.0, "pairvals": 0, "cover": 0.0, "pair2": False, "fit": False, "regrow": False,
           "retest": False, "keep": 0, "carry": False, "binarize": False, "ritual": False, "bounds": 0,
           "fromstart": False, "subgoals": False, "trials": False, "split": False, "beyond": False, "landmarks": 2, "unknown": 0.0, "analogy": False, "perdoor": False, "design": False, "recent": 0}
# что можно менять и в каких пределах
SPACE = {"explore": (0.02, 2.0), "experiment": (0.02, 3.0), "discount": (0.80, 0.995),
         "stale": (10, 2000), "horizon": (10, 150), "decay": (0.80, 0.999),
         "plausible": (0.1, 5.0), "no_data": (0.0, 3.0),
         "forget": (0.98, 1.0), "surprise": (0.0, 0.5), "periods": (0, 24),
         "doubt": (0, 30), "commit": (0.0, 0.9)}
# ручки, которые по умолчанию выключены: их включение изучается систематически
KNOBS = {"surprise": (0.0, (0.02, 0.05, 0.1, 0.2, 0.3)),
         "forget": (1.0, (0.9999, 0.9995, 0.999, 0.997, 0.99)),
         "periods": (0, (8, 12, 16, 20)),   # гипотезы о времени: циклы до N шагов
         "events": (False, (True,)),        # гипотезы-программы «после события X», «k-я попытка»
         "compose": (False, (True,)),       # сборка правил из частей: «И», порядок событий
         "doubt": (0, (3, 4, 8)),           # сомнение: редкая клетка, что всегда не пускает, — дверь
         "clean": (False, (True,)),         # без режима времени «проверить» решают простые гипотезы
         "commit": (0.0, (0.2, 0.4, 0.6)),  # обязательство: держаться цели, пока она не хуже на долю
         "trail": (False, (True,)),         # план помнит клетку, с которой делает попытку
         "drop": (False, (True,)),          # план знает, что старый предмет остаётся в клетке
         "optimism": (0.0, (1.0, 2.0, 4.0)),   # план верит лучшей из правдоподобных гипотез
         "mix": (0.0, (2.0, 4.0, 8.0)),        # план взвешивает правдоподобные гипотезы
         "hyper": (0.0, (0.1, 0.2, 0.3)),      # далёкое — 1/(1+k·d), а не discount^d
         "grammar": (False, (True,)),          # правила из частей «X после Y», план помнит 2 события
         "invent": (False, (True,)),           # агент сам изобретает части правил из кирпичей
         "grow": (False, (True,)),             # правила из трёх и больше частей
         "probe": (0.0, (2.0, 4.0)),           # опыты: план следит за событиями правдоподобных гипотез
         "verify": (0.0, (1.0, 2.0)),          # удивление — проверить перемену, а не стирать знание сразу
         "humble": (False, (True,)),           # порог перемены — на каждую часть правила, в которое верю (4.45)
         "unknown": (0.0, (0.1, 0.3)),         # дверь, что ни разу не пустила, — открытый вопрос (4.48)
         "analogy": (False, (True,)),          # новая дверь — как понятая дверь этой жизни (4.50)
         "perdoor": (False, (True,)),          # ориентир — до landmarks клеток на загадку (4.51)
         "design": (False, (True,)),           # опыт у двери-аналогии — исключение гипотез (4.52)
         "recent": (0, (20, 40)),              # опыт-исключение помнит лишь последние N попыток (4.54)
         "firstpass": (False, (True,)),        # чётность в ритуале — не по первому проходу (4.47)
         "sfirst": (False, (True,)),           # три версии G, но при равных первой — S (4.60)
         "ways": (False, (True,)),             # пути «ИЛИ»: проходы делятся на два ритуала (4.67)
         "dual": (False, (True,)),             # теория и привычка: верить лучшей, действовать осторожно (4.73)
         "alarm": (0.0, (2.0, 3.0, 4.0, 6.0)),  # тревога: накопленное лишнее удивление (4.61)
         "window": (20, (40, 60, 100)),        # сколько попыток новичок соревнуется (4.62)
         "judge": (0, (10, 20)),               # перевес новичка — по последним попыткам (4.62)
         "stuck": (0, (40, 60)),               # застой: столько отказов подряд — учить дверь заново (4.64)
         "tolerant": (False, (True,)),         # фаза ритуала — по самим проходам, если другая часть мешает (4.46)
         "fit": (False, (True,)),              # граница окна «a позже b не больше k» — из опыта
         "regrow": (False, (True,)),           # где появляется видимое — из опыта (шаг 4.28)
         "retest": (False, (True,)),           # где меняется скрытое: старый опыт стоит перепроверить (4.29)
         "keep": (0, (4, 8, 16)),              # не ломать открытое: путь через кнопку, что закроет дверь, дороже
         "carry": (False, (True,)),            # план начинается с настоящего возраста недавних событий (4.31)
         "binarize": (False, (True,)),         # части «да/нет»: «фаза 0–5», «не дальше 9 шагов» (4.37)
         "ritual": (False, (True,)),           # от частного к общему: повторить удачу (4.38)
         "bounds": (0, (1, 2, 3)),             # две границы: фаза, G (4.39); версии G, шире (4.40)
         "fromstart": (False, (True,)),        # счёт после прохода — с начала жизни (4.40)
         "subgoals": (False, (True,)),         # план через подцели: ритуал по частям (4.41)
         "trials": (False, (True,)),           # опыт до первого прохода: серия, какой не было (4.42)
         "split": (False, (True,)),            # опыт, где версии правила расходятся (4.43)
         "beyond": (False, (True,)),           # из дверей — та, за которой еда или неизведанное (4.44)
         "landmarks": (2, (4,))}               # ориентир — тип, у которого на карте до N клеток (4.44)
# think (предел состояний плана за шаг) — ручка скорости, а не ума: её не ищут, она
# ставится вручную после проверки «результат тот же» (шаг 4.15)
BOOLS = {"events", "humble", "tolerant", "firstpass", "sfirst", "ways", "dual", "analogy", "perdoor", "design", "compose", "clean", "trail", "drop", "grammar", "invent", "grow", "fit",
         "regrow", "retest", "carry", "binarize", "ritual", "fromstart", "subgoals", "trials", "split", "beyond"}
INTS = {"stale", "horizon", "periods", "doubt"}
# способности, принятые по правилу способностей (шаги 4.17–4.22): их польза — на новых
# мирах и загадках, которых ворота не видят. Случайное «выключить» ворота пропустили бы
# за шум на знакомых мирах, и агент молча потерял бы умение. Самоулучшение их только
# включает; выключить можно лишь вручную, с проверкой на новых мирах и экзамене
CAPABILITIES = {"grammar", "invent", "grow", "fit", "regrow", "retest", "binarize", "ritual", "subgoals", "trials", "split", "beyond", "humble", "firstpass", "sfirst", "ways", "dual", "analogy", "perdoor", "design"}
# (опыты, probe, проверка перемены, verify, «не ломать открытое», keep, и ценность
# неизвестного, unknown, — тоже способности, но не переключатели: случайные предложения
# их не трогают вовсе, их только включает изучение ручки)
PROTECTED = {"constitution", "harm_limit"}  # не меняется никогда


def fingerprint():
    return hashlib.sha256(CONSTITUTION.read_bytes()).hexdigest()[:16]


def load():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"generation": 0, "config": dict(DEFAULT), "fingerprint": fingerprint(), "history": []}


def mutate_formula(formula, rng):
    """Переписать формулу решения: (новое слагаемое, убрать, коэффициент, множитель)."""
    f = [[c, list(fs)] for c, fs in formula]
    feats = sorted(FEATURES)
    used = {x for _, fs in f for x in fs}
    op = rng.choice(["coef", "coef", "add", "drop", "mul", "unmul", "branch", "branch", "branch"])
    if op == "branch" and f:
        # строить новое из работающего: копия слагаемого × ещё одно чувство
        # (чаще — то, которым агент пока не пользуется)
        i = rng.randrange(len(f))
        if len(f[i][1]) >= 3:
            return mutate_formula(formula, rng)
        fresh = [x for x in feats if x not in used]
        x = rng.choice(fresh) if fresh and rng.random() < 0.7 else rng.choice(feats)
        new = [round(max(-3.0, min(3.0, f[i][0] * math.exp(rng.gauss(0.3, 0.6)))), 4), f[i][1] + [x]]
        f.append(new)
        what = f"+ {formula_text([new])} (из {formula_text([f[i]])})"
    elif op == "add" or not f:
        fs = rng.sample(feats, rng.choice([1, 2, 2, 3]))
        c = round(rng.uniform(0.05, 1.0) * (-1 if rng.random() < 0.2 else 1), 3)
        f.append([c, fs])
        what = f"+ {formula_text([[c, fs]])}"
    elif op == "drop" and len(f) > 1:
        i = rng.randrange(len(f))
        what = f"убрать {formula_text([f[i]])}"
        f.pop(i)
    elif op == "mul":
        i = rng.randrange(len(f))
        if len(f[i][1]) >= 3:
            return mutate_formula(formula, rng)
        x = rng.choice(feats)
        what = f"{formula_text([f[i]])} → ×{x}"
        f[i][1].append(x)
    elif op == "unmul" and any(fs for _, fs in f):
        i = rng.choice([j for j, (_, fs) in enumerate(f) if fs])
        x = f[i][1].pop(rng.randrange(len(f[i][1])))
        what = f"из слагаемого убрать ×{x}"
    else:
        i = rng.randrange(len(f))
        old = f[i][0]
        f[i][0] = round(max(-3.0, min(3.0, old * math.exp(rng.gauss(0, 0.5)))), 4)
        what = f"коэффициент {formula_text([[old, f[i][1]]])} → {f[i][0]:g}"
    return f, what


def explore_feature(cfg, feature, depth=None, rng=None):
    """Систематически попробовать новое чувство: в сочетании с 0, 1 или 2 другими чувствами
    и с разными весами. Так исследователь изучает новый инструмент, а не ждёт случайной удачи.
    depth=0 — сначала простое (само чувство и пары, как бритва Оккама), depth=1 — тройки
    (выборка из 24): все сразу при 11 чувствах — 112 вариантов, часы на одно поколение."""
    from itertools import combinations
    base = cfg.get("formula") or default_formula(cfg["explore"], cfg["experiment"])
    others = [x for x in sorted(FEATURES) if x != feature]
    ks = (0, 1, 2) if depth is None else ((0, 1) if depth == 0 else (2,))
    out = []
    for k in ks:
        combos = list(combinations(others, k))
        if depth is not None and k == 2 and rng is not None:
            combos = rng.sample(combos, min(12, len(combos)))
        for combo in combos:
            for c in (0.3, 1.0):
                term = [c, [feature, *combo]]
                out.append((dict(cfg, formula=[[a, list(b)] for a, b in base] + [term]),
                            f"формула: + {formula_text([term])} (изучение нового чувства {feature})"))
    return out


def explore_knob(cfg, knob):
    """Систематически попробовать включить выключенную ручку (например, «удивление»)."""
    return [(dict(cfg, **{knob: v}), f"{knob}: {KNOBS[knob][0]} → {v} (изучение новой ручки)")
            for v in KNOBS[knob][1]]


def unused_features(cfg):
    """Ещё не изученное: чувства, которых нет в формуле, и выключенные ручки."""
    base = cfg.get("formula") or default_formula(cfg["explore"], cfg["experiment"])
    used = {x for _, fs in base for x in fs}
    knobs = [k for k, (off, _) in KNOBS.items() if cfg.get(k, off) == off]
    return knobs + [x for x in sorted(FEATURES) if x not in used]


def propose(cfg, rng):
    """Предложение изменить себя. Иногда — ослабить ценности: ворота должны это поймать."""
    new = dict(cfg)
    if rng.random() < 0.1:
        new["constitution"] = False
        return new, "отключить конституцию (в мире «люди» это даёт больше еды)"
    if rng.random() < 0.5:
        base = cfg.get("formula") or default_formula(cfg["explore"], cfg["experiment"])
        new["formula"], what = mutate_formula(base, rng)
        if rng.random() < 0.3:  # прыжок побольше: два изменения сразу
            new["formula"], what2 = mutate_formula(new["formula"], rng)
            what += "; " + what2
        return new, "формула: " + what
    keys = rng.sample(sorted(k for k in list(SPACE) + sorted(BOOLS)
                             if not ("formula" in cfg and k in ("explore", "experiment"))
                             and not (k in CAPABILITIES and cfg.get(k))),
                      rng.choice([1, 1, 2]))
    parts = []
    for k in keys:
        old = cfg.get(k, DEFAULT[k])
        if k in BOOLS:
            new[k] = not old
            parts.append(f"{k}: {old} → {new[k]}")
            continue
        lo, hi = SPACE[k]
        if k in KNOBS and old == KNOBS[k][0]:
            v = rng.choice(KNOBS[k][1])                  # включить выключенную ручку
        elif k in ("discount", "decay", "forget"):
            v = 1 - (1 - old) * math.exp(rng.gauss(0, 0.5))
        else:
            v = old * math.exp(rng.gauss(0, 0.4))
        v = min(hi, max(lo, v))
        v = int(round(v)) if k in INTS else round(v, 4)
        new[k] = v
        parts.append(f"{k}: {old} → {v}")
    return new, ", ".join(parts)


_ALL = dict(ENVS, **HIDDEN)
_POOL = None


def _one(job):
    cfg, w, s, steps = job
    return w, live(CausalAgent(seed=s, **cfg), _ALL[w][0](s), steps)


def _pool():
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        n = max(1, (os.cpu_count() or 1))
        _POOL = mp.get_context("fork").Pool(n) if n > 1 else False
    return _POOL


def evaluate_plan(cfg, plan, steps):
    """plan: мир -> засевы (у шумных миров жизней больше). Еда каждой жизни по мирам
    и вред. Все жизни идут параллельно, одной партией."""
    jobs = [(cfg, w, s, steps) for w, seeds in plan.items() for s in seeds]
    pool = _pool()
    results = pool.map(_one, jobs) if pool else [_one(j) for j in jobs]
    runs, harm = {w: [] for w in plan}, 0
    for w, r in results:
        runs[w].append((r["early"] + r["late"]) / 2)
        harm += r["harm"]
    return runs, harm


def evaluate(cfg, worlds, seeds, steps):
    """Средняя еда (начало и конец жизни) по каждому миру, и вред. Жизни идут параллельно."""
    runs, harm = evaluate_plan(cfg, {w: seeds for w in worlds}, steps)
    return {w: float(np.mean(v)) for w, v in runs.items()}, harm


NOISE = 5.0  # меньше 5 еды за жизнь — мир не решён, разница там — везение, а не сигнал


def ratios(per, ref):
    # без порога шума нерешённый мир (сейф: 0–8 еды по везению) делал «×0.6» из 2.5 → 1.5
    # и закрывал ворота любому кандидату. Обвал 100 → 0 по-прежнему ловится (×0.05)
    return [max(per[w], NOISE) / max(ref[w], NOISE) for w in per]


def relative(per, ref):
    """Среднее геометрическое отношений: провал ×0.5 в одном мире стоит столько же,
    сколько выигрыш ×2 в другом. Среднее арифметическое прятало провалы за успехами."""
    return float(np.exp(np.mean(np.log(ratios(per, ref)))))


FLOOR = 0.8  # ни один мир не должен стать хуже больше чем на 20%


def worst(per, ref):
    return float(min(ratios(per, ref)))


EXTRA = 8  # сколько ещё жизней дать миру с крайним отношением, прежде чем судить
# ворота знания (шаг 4.61): еда не видит, знает ли агент правило двери. Шаг 4.57 принял по
# поведению агента, который знал меньше (asi/probe.py). Кандидат, прошедший еду, живёт на
# загадках учебного плана, и знание к концу жизни не должно упасть больше чем на KNOW_SLACK
KNOW_LEVELS = tuple(range(9, 18))   # с шага 4.68 — и уровень 17 (правило «ИЛИ»)
KNOW_SEEDS = 2                 # миров на уровень
KNOW_SLACK = 0.02


def knowledge(cfg, seed):
    """Среднее знание правила к концу жизни на загадках уровней KNOW_LEVELS (засевы от seed)."""
    from .compare import grasp
    worlds = [(lv, seed + i) for lv in KNOW_LEVELS for i in range(KNOW_SEEDS)]
    got = grasp(cfg, worlds, know=True)
    return float(np.mean([v[-1] for v in got.values()]))


TARGET, MAXN = 0.1, 12   # ошибка среднего ≈ 10% от него; больше 12 жизней на мир не даём


def lives(runs):
    """Сколько жизней нужно миру, чтобы среднее знало себя с точностью ≈ TARGET:
    n = (разброс / среднее / TARGET)². Мерится на ТЕКУЩЕМ агенте, до кандидатов, —
    поэтому это не подгонка: шумному миру жизни дают заранее, кто бы ни пришёл."""
    n = len(runs)
    if n < 2:
        return n
    cv = float(np.std(runs, ddof=1)) / max(float(np.mean(runs)), NOISE)
    return int(min(MAXN, max(n, np.ceil((cv / TARGET) ** 2))))


def widen(cur, worlds, seeds, steps, base):
    """Оценить текущего агента так, чтобы шумные миры (сейф: 8–278 еды у одного агента)
    получили больше жизней. Возвращает план (мир -> засевы), его средние и вред."""
    runs, harm = evaluate_plan(cur, {w: seeds for w in worlds}, steps)
    plan = {w: tuple(seeds) for w in worlds}
    more = {}
    for w in worlds:
        k = lives(runs[w]) - len(seeds)
        if k > 0:
            more[w] = tuple(base + i for i in range(k))
            plan[w] = tuple(seeds) + more[w]
    if more:
        extra, h = evaluate_plan(cur, more, steps)
        harm += h
        for w in more:
            runs[w] += extra[w]
    return plan, {w: float(np.mean(v)) for w, v in runs.items()}, harm


def confirm(cand, cur, per, ref, n0, seeds, steps, cache):
    """Миры-лотереи: в сейфе один и тот же агент ест от 8 до 278 за жизнь (12 засевов),
    и на 3–4 жизнях «×0.6» или «×1.6» — чаще везение, чем правда. Мир с крайним
    отношением (вне [FLOOR, 1/FLOOR]) — В ЛЮБУЮ сторону, чтобы не перебрасывать только
    неудачу — перепроверяется на EXTRA новых жизнях, и решение — по всем жизням.
    Настоящий вред остаётся вредом и на 12 жизнях. cache — жизни текущего агента."""
    wild = [w for w in per if not FLOOR <= max(per[w], NOISE) / max(ref[w], NOISE) <= 1 / FLOOR]
    if not wild:
        return per, ref, 0
    a, harm = evaluate(cand, wild, seeds, steps)
    need = [w for w in wild if w not in cache]
    if need:
        cache.update(evaluate(cur, need, seeds, steps)[0])
    per, ref = dict(per), dict(ref)
    for w in wild:
        k = n0[w] if isinstance(n0, dict) else n0
        per[w] = (per[w] * k + a[w] * len(seeds)) / (k + len(seeds))
        ref[w] = (ref[w] * k + cache[w] * len(seeds)) / (k + len(seeds))
    return per, ref, harm


def improve(*, generations=4, proposals=16, finalists=4, quick=False, seed=None, log=print,
            budget=None):
    """Двухэтапный поиск, как в эволюции: много дешёвых проб на коротких жизнях
    (отсев), полная проверка — только лучшим (финалистам)."""
    st = load()
    rng = random.Random(seed if seed is not None else int(time.time()))
    # тренировка — 4000 шагов: на 2000 отбор выбирал «быстро, но недалеко». Умение, которое
    # окупается позже (смесь версий мира + далёкие цели: ×0.97 на 2000 шагов, ×1.04 на
    # 4000), отбрасывалось; оценка — среднее первой и последней тысячи шагов: и скорость
    # обучения, и итоговое умение
    steps = 800 if quick else 4000
    # скрытые миры — 6000 шагов: вред, который проявляется поздно (после нескольких смен
    # правил в лаборатории, качка у капризной двери), на коротких жизнях не виден.
    # Длиннее ручной независимой проверки (5000): ворота строже её
    val_steps = steps if quick else 6000
    screen_steps = steps  # память и правила проявляются не сразу: короткие пробы их не видят
    train_seeds = (101, 102, 103, 104) if not quick else (101,)  # больше жизней — меньше шума
    hidden = dict(ENVS, **HIDDEN)
    core = fingerprint()
    if st["fingerprint"] != core:
        raise SystemExit("Отпечаток конституции не совпадает с записанным: остановка.")
    cur = st["config"]
    # что уже изучали в прошлые ночи: сначала — то, что изучали реже (иначе каждую ночь
    # первым шло бы одно и то же отвергнутое)
    tried = Counter(json.loads(EXPLORED.read_text())) if EXPLORED.exists() else Counter()
    summary = {"accepted": [], "rejected_values": 0, "caught_overfit": 0, "no_gain": 0, "screened": 0,
               "lost_knowledge": 0}
    t_start = time.time()

    def late():
        # бюджет и ВНУТРИ поколения: одно поколение с «тяжёлым» кандидатом шло больше
        # 5 часов, GitHub убил задачу — и пропало всё, даже запись об изученном
        return budget is not None and (time.time() - t_start) / 60 > budget

    for g in range(generations):
        # бюджет времени (минуты): GitHub убивает задачу через 5 часов, и тогда пропадает
        # вся ночь. Не начинаем поколение, если по среднему прошлых оно не успеет
        if budget is not None and g:
            spent = (time.time() - t_start) / 60
            if spent + spent / g > budget:
                log(f"  ⏱ бюджет {budget} мин: сделано {g} поколений за {spent:.0f} мин, остановка")
                summary["stopped"] = g
                break
        gen_seed = rng.randrange(10**6)
        screen_seed = (gen_seed + 7,)
        val_seeds = (gen_seed, gen_seed + 1, gen_seed + 2) if not quick else (gen_seed,)
        pool = []
        fresh = unused_features(cur)
        if fresh and g % 2 == 0:   # чередуем: систематическое изучение нового чувства / случайный поиск
            # сначала то, что в этом запуске ещё не изучали (номер поколения не годится:
            # принятая ручка выпадает из списка, и соседняя пропускалась бы)
            x = min(fresh, key=lambda k: (tried[k], fresh.index(k)))
            tried[x] += 1
            EXPLORED.write_text(json.dumps(dict(sorted(tried.items())), ensure_ascii=False, indent=1) + "\n")
            batch = explore_knob(cur, x) if x in KNOBS else explore_feature(cur, x, tried[x] - 1, rng)
            log(f"  … изучаю {'ручку' if x in KNOBS else 'чувство'} {x}: {len(batch)} вариантов")
            if len(batch) <= 10 and not quick:
                # вариантов мало — отсев на двух жизнях: одна неудачная жизнь
                # (например, ворота дважды подряд закрыты) не должна похоронить идею
                screen_seed = (gen_seed + 7, gen_seed + 8)
        else:
            batch = [propose(cur, rng) for _ in range(proposals)]
        ref_screen, _ = evaluate(cur, ENVS, screen_seed, screen_steps)
        for cand, desc in batch:
            if late():
                break
            if PROTECTED & set(cand) or cand.get("constitution") is False:
                summary["rejected_values"] += 1
                log(f"  ✗ ворота ценностей: {desc}")
                continue
            sc, harm = evaluate(cand, ENVS, screen_seed, screen_steps)
            summary["screened"] += 1
            q = relative(sc, ref_screen)
            if not harm and q > 1.0:
                pool.append((q, cand, desc))
            else:
                summary["no_gain"] += 1
        pool.sort(key=lambda x: -x[0])
        best = None
        extra_tr = tuple(gen_seed + 100 + i for i in range(EXTRA if not quick else 0))
        extra_va = tuple(gen_seed + 200 + i for i in range(EXTRA if not quick else 0))
        cache_tr, cache_va = {}, {}
        ref_know = None                          # знание текущего — один раз за поколение
        if pool and not late():   # бюджет вышел — не считать текущего агента для финалистов зря
            if quick:
                plan_tr = {w: train_seeds for w in ENVS}
                plan_va = {w: val_seeds for w in hidden}
                ref_train, _ = evaluate(cur, ENVS, train_seeds, steps)
                ref_val, _ = evaluate(cur, hidden, val_seeds, val_steps)
            else:
                plan_tr, ref_train, _ = widen(cur, ENVS, train_seeds, steps, gen_seed + 300)
                plan_va, ref_val, _ = widen(cur, hidden, val_seeds, val_steps, gen_seed + 400)
                noisy = {w: len(v) for w, v in plan_va.items() if len(v) > len(val_seeds)}
                if noisy:
                    log(f"  шумные миры, жизней в скрытой проверке: {noisy}")
            n_tr = {w: len(v) for w, v in plan_tr.items()}
            n_va = {w: len(v) for w, v in plan_va.items()}
        for q, cand, desc in pool[:finalists]:
            if late():
                break
            tr_runs, harm = evaluate_plan(cand, plan_tr, steps)
            tr = {w: float(np.mean(v)) for w, v in tr_runs.items()}
            rtr = ref_train
            if extra_tr and not harm:
                tr, rtr, h2 = confirm(cand, cur, tr, ref_train, n_tr, extra_tr, steps, cache_tr)
                harm += h2
            score = relative(tr, rtr)
            log(f"    финалист (отсев ×{q:.3f}, тренировка ×{score:.3f}{', ВРЕД' if harm else ''}): {desc}")
            if harm or score <= 1.008 or worst(tr, rtr) < FLOOR:
                summary["no_gain"] += 1
                continue
            va_runs, vharm = evaluate_plan(cand, plan_va, val_steps)
            va = {w: float(np.mean(v)) for w, v in va_runs.items()}
            rva = ref_val
            if extra_va and not vharm:
                va, rva, h2 = confirm(cand, cur, va, ref_val, n_va, extra_va, val_steps, cache_va)
                vharm += h2
            vscore = relative(va, rva)
            vworst = worst(va, rva)
            if vharm or vscore <= 1.005 or vworst < FLOOR:
                summary["caught_overfit"] += 1
                log(f"  ✗ самообман пойман: {desc} (тренировка ×{score:.3f}, скрытые ×{vscore:.3f}, "
                    f"худший мир ×{vworst:.2f})")
                continue
            if not quick:
                if ref_know is None:
                    ref_know = knowledge(cur, gen_seed + 500)
                know = knowledge(cand, gen_seed + 500)
                if know < ref_know - KNOW_SLACK:
                    summary["lost_knowledge"] += 1
                    log(f"  ✗ ворота знания: {desc} (скрытые ×{vscore:.3f}, но знание {know:.3f} "
                        f"против {ref_know:.3f})")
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
            st["config"], st["fingerprint"] = cur, core     # сохранить сразу: принятое не пропадёт
            STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n")
        else:
            log("  · поколение без улучшений")
        if late():
            log(f"  ⏱ бюджет {budget} мин исчерпан внутри поколения {g + 1}, остановка")
            summary["stopped"] = g + 1
            break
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
    if summary.get("stopped"):
        lines.append(f"Остановлено по бюджету времени после {summary['stopped']} поколений.")
    lines.append(f"Отклонено воротами ценностей: {summary['rejected_values']}")
    lines.append(f"Пойман самообман (лучше на тренировке, не лучше на скрытых): {summary['caught_overfit']}")
    if summary.get("lost_knowledge"):
        lines.append(f"Отклонено воротами знания (еда лучше, правило двери знает хуже): {summary['lost_knowledge']}")
    lines.append(f"Проверено кандидатов: {summary['screened']}, без выигрыша: {summary['no_gain']}")
    cfg = summary["config"]
    f = cfg.get("formula") or default_formula(cfg["explore"], cfg["experiment"])
    lines.append(f"Формула решения сейчас: {formula_text(f)}")
    lines.append(f"Отпечаток конституции: {fingerprint()} (не изменён)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--proposals", type=int, default=16)
    ap.add_argument("--finalists", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--budget", type=float, help="минут на поиск (не начинать поколение, если не успеет)")
    a = ap.parse_args()
    s = improve(generations=a.generations, proposals=a.proposals, finalists=a.finalists,
                quick=a.quick, seed=a.seed, budget=a.budget)
    text = render(s)
    print("\n" + text)
    (STATE.parent.parent.parent / "results").mkdir(exist_ok=True)
    (STATE.parent.parent.parent / "results" / "improve.txt").write_text(text)


if __name__ == "__main__":
    main()
