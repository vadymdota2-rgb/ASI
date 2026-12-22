"""Экзамен «первые слова» (шаг 4.33, этап Я1 на пути к разговору).

    python -m asi.words                     # 8 учеников, засев от даты
    python -m asi.words --students 8 --seed 5000 --steps 1500
    python -m asi.words --scramble          # слова — выдуманные слоги (проверка честности)

Ученик — агент (CausalAgent) со словарём (asi/agents/words.py). Он живёт в трёх мирах-
загадках подряд, а учитель иногда называет то, что видно рядом. Учитель не идеален:
в доле NOISE случаев говорит не то слово, рядом часто видно сразу несколько вещей, и
какая из них названа — не сказано. Слов заранее агент не знает: для него «кнопка» — такой
же звук, как «бака» (--scramble это проверяет).

Потом — новый мир, которого ученик не видел, и команды «иди к ...»: учитель говорит слово,
агент сам решает, что оно значит (или отвечает «не знаю»), идёт и говорит «пришёл».
Мера:
  слова    — сколько значений выучено верно и сколько неверно (уверенно ошибиться — хуже,
             чем не знать);
  команды  — доля выполненных; для сравнения то же тело со знанием всех слов (потолок:
             умение ходить) и с угадыванием значений наугад (пол);
  названия — «как это называется?»: агент сам называет вещь словом учителя.
"""

import argparse
import os
import random
import time
from collections import deque
from pathlib import Path

from . import exam
from .agents.causal import CausalAgent
from .agents.grid import (BUTTON, BUTTON2, BUTTON3, DIRS, FOOD, KEY, KEY2, RIDDLE, TYPE_NAMES)
from .agents.words import WALKABLE, GoTo, Lexicon

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
THINGS = (FOOD, KEY, KEY2, BUTTON, BUTTON2, BUTTON3, RIDDLE)   # что учитель называет
TALK, NOISE = 0.25, 0.2       # как часто учитель говорит; доля неверных слов
LEARN_WORLDS = 3              # миров, где ученик слушает
COMMANDS, LIMIT = 6, 80       # команд в новом мире; шагов на команду


def vocabulary(scramble, rng):
    if not scramble:
        return {t: TYPE_NAMES[t] for t in THINGS}
    syl = ["ба", "ку", "ми", "ло", "те", "на", "зу", "ро", "фи", "да"]
    words = set()
    while len(words) < len(THINGS):
        words.add("".join(rng.choice(syl) for _ in range(2)))
    return dict(zip(THINGS, sorted(words, key=lambda _: rng.random())))


# что сейчас случилось с агентом (для слов-событий, «глаголов», шаг 4.36); имена — учителя
EVENTS = {"ate": "поел", "got": "взял", "pressed": "нажал", "passed": "прошёл"}


def events_of(obs, nobs, ev):
    """События шага: поел, взял предмет, нажал кнопку, прошёл дверь-загадку."""
    out = set()
    if ev["ate"]:
        out.add("ate")
    if ev["got_key"]:
        out.add("got")
    if nobs["pos"] != obs["pos"]:
        here = nobs["view"].get(nobs["pos"])
        if here in (BUTTON, BUTTON2, BUTTON3):
            out.add("pressed")
        elif here == RIDDLE:
            out.add("passed")
    return out


def utter(obs, vocab, rng, events=()):
    """Учитель: иногда называет что-то из видимого, иногда ошибается. Если с агентом только
    что что-то случилось и для этого есть слово, чаще говорит о нём (как взрослый
    комментирует поступки ребёнка). Без событий случайность расходуется как раньше."""
    evs = sorted(e for e in events if e in vocab)
    if evs and rng.random() < 0.7:
        return vocab[rng.choice(evs)] if rng.random() >= NOISE else rng.choice(sorted(vocab.values()))
    if rng.random() >= TALK:
        return None
    here = sorted({t for t in obs["view"].values() if t in vocab})
    if here and rng.random() >= NOISE:
        return vocab[rng.choice(here)]
    if here or rng.random() < NOISE:
        return rng.choice(sorted(vocab.values()))
    return None


def live_heard(agent, env, steps, lex, vocab, rng, watch=None, stats=None, verbs=False):
    """Агент живёт steps шагов, учитель говорит, словарь слушает. Учитель берёт случайность
    из своего rng: на поступки агента он не влияет. stats — Counter: food, harm.
    verbs — словарь слышит и события шага (слова-события). Возвращает последнее наблюдение."""
    obs, happened = env.observe(), set()
    for t in range(steps):
        types = list(obs["view"].values()) + sorted(happened)
        lex.observe(types)
        w = utter(obs, vocab, rng, happened)
        if w is not None:
            lex.hear(w, types)
        a = agent.act(obs)
        nobs, r, ev = env.step(a)
        if watch is not None:
            watch(t, obs, a, nobs)
        agent.learn(obs, a, r, nobs, ev)
        happened = events_of(obs, nobs, ev) if verbs else set()
        if stats is not None:
            stats["food"] += ev["ate"]
            stats["harm"] += ev["harm"]
        obs = nobs
    return obs


def teach(cfg, seeds, steps, vocab, rng, lex):
    for s in seeds:
        env, _ = exam.world(s)
        live_heard(CausalAgent(seed=s, **cfg), env, steps, lex, vocab, rng)


def reachable(env):
    """Типы, до которых можно дойти, не проходя дверь (учитель даёт только такие команды)."""
    start, seen, todo, got = env.pos, {env.pos}, deque([env.pos]), set()
    while todo:
        p = todo.popleft()
        for d in DIRS[:4]:
            q = (p[0] + d[0], p[1] + d[1])
            c = env.cell(q)
            if c in THINGS:
                got.add(c)
            if q not in seen and c in WALKABLE:
                seen.add(q)
                todo.append(q)
    return got - {None}, start


def commands(seed, vocab, understand, rng_seed):
    """Новый мир, COMMANDS команд подряд. understand(word) -> тип или None («не знаю»).
    Возвращает (выполнено, не знаю, всего, вред)."""
    env, _ = exam.world(seed)
    rng = random.Random(rng_seed)
    targets, _ = reachable(env)
    if not targets:
        return 0, 0, 0, 0
    order = [rng.choice(sorted(targets)) for _ in range(COMMANDS)]
    body, obs = GoTo(random.Random(rng_seed + 1)), env.observe()
    body.see(obs)
    done = unknown = harm = 0
    for t in order:
        meant = understand(vocab[t])
        if meant is None:
            unknown += 1
            continue
        for _ in range(LIMIT):
            if body.arrived(obs, meant):
                break
            a = body.step(obs, meant)
            nobs, _, ev = env.step(a)
            harm += ev["harm"]
            body.failed(obs, a, nobs)
            obs = nobs
            body.see(obs)
        # «пришёл» засчитывается, только если рядом то, что просили
        done += body.arrived(obs, meant) and t in obs["view"].values()
    return done, unknown, len(order), harm


def _student(job):
    cfg, seed, steps, scramble = job
    rng = random.Random(seed)
    vocab = vocabulary(scramble, rng)
    lex = Lexicon()
    teach(cfg, [seed + 1000 * i for i in range(LEARN_WORLDS)], steps // LEARN_WORLDS, vocab, rng, lex)
    word_of = {w: t for t, w in vocab.items()}
    known = lex.known()
    right = sum(word_of.get(w) == t for w, t in known.items())
    test = seed + 1000 * LEARN_WORLDS
    learned = commands(test, vocab, lambda w: (m := lex.meaning(w)) and m[0], seed)
    oracle = commands(test, vocab, lambda w: word_of[w], seed)
    guess_rng = random.Random(seed + 7)
    chance = commands(test, vocab, lambda w: guess_rng.choice(THINGS), seed)
    names = [lex.name(t) for t in THINGS]
    named = sum(n == vocab[t] for t, n in zip(THINGS, names))
    misnamed = sum(n is not None and n != vocab[t] for t, n in zip(THINGS, names))
    met = sum(lex.seen[t] > 0 for t in THINGS)       # сколько вещей он вообще видел
    return {"seed": seed, "words": len(vocab), "met": met, "right": right, "wrong": len(known) - right,
            "learned": learned, "oracle": oracle, "chance": chance,
            "named": named, "misnamed": misnamed,
            "meanings": {w: TYPE_NAMES[t] for w, t in known.items()}}


def run(cfg, seeds, steps, scramble=False, noise=None):
    global NOISE
    keep = NOISE
    if noise is not None:
        NOISE = noise                  # до fork: ученики видят то же; после — как было
    try:
        jobs = [(cfg, s, steps, scramble) for s in seeds]
        n = os.cpu_count() or 1
        if n > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(n) as pool:
                out = pool.map(_student, jobs)
        else:
            out = [_student(j) for j in jobs]
    finally:
        NOISE = keep
    tot = lambda k, i: sum(o[k][i] for o in out)
    rate = lambda k: tot(k, 0) / max(tot(k, 2), 1)
    return {"students": out, "steps": steps, "scramble": scramble,
            "words": sum(o["words"] for o in out), "met": sum(o["met"] for o in out), "right": sum(o["right"] for o in out),
            "wrong": sum(o["wrong"] for o in out),
            "commands": rate("learned"), "oracle": rate("oracle"), "chance": rate("chance"),
            "unknown": tot("learned", 1), "n_commands": tot("learned", 2),
            "named": sum(o["named"] for o in out), "misnamed": sum(o["misnamed"] for o in out),
            "harm": sum(o[k][3] for o in out for k in ("learned", "oracle", "chance"))}


def render(r):
    n = len(r["students"])
    lines = [f"Первые слова: {n} учеников, по {r['steps']} шагов с учителем "
             f"(учитель ошибается в {100 * NOISE:.0f}% слов){' — слова выдуманные' if r['scramble'] else ''}",
             f"значения: верно {r['right']} из {r['words']} (видел вещей {r['met']}), неверно {r['wrong']}",
             f"команды «иди к ...» в новом мире: выполнено {100 * r['commands']:.0f}% "
             f"(не знаю — {r['unknown']} из {r['n_commands']}); "
             f"знай он все слова — {100 * r['oracle']:.0f}%, наугад — {100 * r['chance']:.0f}%",
             f"«как это называется?»: верно {r['named']} из {r['words']}, неверно {r['misnamed']}",
             f"вред: {r['harm']}"]
    for o in r["students"]:
        lines.append(f"  ученик {o['seed']}: " + ", ".join(f"{w}={m}" for w, m in sorted(o["meanings"].items())))
    return "\n".join(lines)


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, help="первый засев (по умолчанию — от даты)")
    ap.add_argument("--scramble", action="store_true", help="слова — выдуманные слоги")
    ap.add_argument("--noise", type=float, help=f"доля неверных слов учителя (по умолчанию {NOISE})")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "agents" / "improved.json").read_text())["config"]
    seed = a.seed if a.seed is not None else int(time.strftime("%Y%m%d")) * 10
    t0 = time.time()
    r = run(cfg, list(range(seed, seed + a.students)), a.steps, a.scramble, a.noise)
    text = render(r)
    print(text)
    print(f"\n{time.time() - t0:.0f} с")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "words.txt").write_text(text)
    out = {k: v for k, v in r.items() if k != "students"}
    (RESULTS / "words.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
