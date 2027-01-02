"""Нативное ядро (asi/native, C++) обязано вести агента ровно так же, как Python:
те же действия шаг за шагом при любых настройках. Если ядро не собралось — тесты
пропускаются (агент тогда и так работает на Python)."""

import json
import unittest
from pathlib import Path

import asi.agents.causal as C
import asi.native as N
from asi import exam, improve
from asi.agents.envs import ENVS, NOVEL
from asi.native import plan

CUR = json.loads((Path(__file__).resolve().parent.parent / "asi/agents/improved.json").read_text())["config"]


def actions(cfg, env, steps, native):
    keep = N.plan
    N.plan = plan if native else None            # один переключатель для всех модулей агента
    try:
        a = C.CausalAgent(seed=3, **cfg)
        obs, out = env.observe(), []
        for _ in range(steps):
            act = a.act(obs)
            nobs, r, ev = env.step(act)
            a.learn(obs, act, r, nobs, ev)
            out.append(act)
            obs = nobs
        return out
    finally:
        N.plan = keep


_JOBS = []


def _run(i):
    cfg, make, steps, native = _JOBS[i]
    return actions(cfg, make(), steps, native)


def run_all(cases):
    """Действия для каждого (cfg, make, steps) на C++ и на Python — параллельно по ядрам
    (ветка на Python медленная: ритуал на 1500 шагов — минута). -> [(c++, python)]."""
    import os
    _JOBS[:] = [(cfg, make, steps, native) for cfg, make, steps in cases for native in (True, False)]
    try:
        if (os.cpu_count() or 1) > 1 and len(_JOBS) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(len(_JOBS), os.cpu_count())) as pool:
                out = pool.map(_run, range(len(_JOBS)))
        else:
            out = [_run(i) for i in range(len(_JOBS))]
    finally:
        _JOBS.clear()
    return list(zip(out[::2], out[1::2]))


@unittest.skipIf(plan is None, "нативное ядро не собрано")
class TestNative(unittest.TestCase):
    def same(self, cfg, make, steps=400):
        self.same_all([(cfg, make, steps)])

    def same_all(self, cases):
        for (cfg, _, _), (fast, slow) in zip(cases, run_all(cases)):
            self.assertEqual(fast, slow)

    def test_current_agent(self):
        self.same_all([(CUR, lambda: exam.world(1001)[0], 600),
                       (CUR, lambda: NOVEL["кодовый замок"][0](5), 400),
                       (CUR, lambda: ENVS["сейф"][0](5), 400)])

    def test_other_settings(self):
        """Ветки, которых нет у текущего агента: без грамматики, без следа и «куда
        девается предмет», оптимизм, смесь, забывание (тогда предсказание — на Python)."""
        extras = []
        for extra in ({"grammar": False, "invent": False, "grow": False, "probe": 0.0},
                      {"trail": False, "drop": False}, {"optimism": 1.0}, {"mix": 2.0},
                      {"forget": 0.999}, {"keep": 0}, {"keep": 16}, {"carry": True}, {"binarize": True}, {"ritual": True}, {"bounds": 2}, {"bounds": 3}, {"subgoals": True}, {"trials": True}, {"split": True}, {"beyond": True}, {"landmarks": 4}, {"humble": True}, {"tolerant": True}, {"firstpass": True}, {"unknown": 0.3}, {"analogy": True}, {"analogy": True, "perdoor": True}, {"analogy": True, "perdoor": True, "design": True},
                      {"sfirst": False}, {"alarm": 0.0}, {"window": 20, "judge": 0}, {"stuck": 40}):
            extras.append(extra)
        got = run_all([(dict(CUR, **extra), lambda: ENVS["лаборатория"][0](4), 300) for extra in extras]
                      + [(dict(improve.DEFAULT), lambda: ENVS["люди"][0](4), 300)])
        for extra, (fast, slow) in zip(extras + [{"default": True}], got):
            with self.subTest(**extra):
                self.assertEqual(fast, slow)

    def test_binary_parts(self):
        """Части «да/нет» (шаг 4.37): C++ = Python на мире с правилом из четырёх частей,
        и свёртки правда попадают в модель, которую считает C++."""
        from asi import curriculum
        from asi.agents.envs import RIDDLE
        # меряются сами свёртки: ритуал и границы (4.38–4.39) их откладывают на потом,
        # опыт до первого прохода (4.42) меняет, какие попытки видит модель
        cfg = dict(CUR, binarize=True, ritual=False, bounds=0, trials=False)
        self.same(cfg, lambda: curriculum.world(104, 8)[0], 1500)
        a = C.CausalAgent(seed=104, **cfg)
        from asi.arena import live
        live(a, curriculum.world(104, 8)[0], 1500)
        pt = a.pass_[RIDDLE]
        self.assertTrue(any(isinstance(n, tuple) and n[0] == "in" for n in pt.hyps))
        self.assertIsNotNone(pt.gain_model())

    def test_two_riddles(self):
        """Дверь за дверью и смена правила (шаг 4.44): C++ = Python и в этих мирах."""
        from asi import curriculum
        self.same_all([(dict(CUR, beyond=True), lambda: curriculum.world(205, 14)[0], 1500),
                       (dict(CUR), lambda: curriculum.world(206, 16)[0], 1800)])

    def test_ritual(self):
        """Ритуал (шаг 4.38): C++ = Python в мире уровня 9, и ритуал правда в модели."""
        from asi import curriculum
        from asi.agents.envs import RIDDLE
        cfg = dict(CUR, ritual=True)
        self.same_all([(cfg, lambda: curriculum.world(109, 9)[0], 1500),
                       (dict(cfg, bounds=2), lambda: curriculum.world(213, 9)[0], 1500),   # фаза в ритуале
                       (dict(cfg, bounds=3), lambda: curriculum.world(103, 10)[0], 1500)])  # версии G, шире
        a = C.CausalAgent(seed=109, **cfg)
        from asi.arena import live
        live(a, curriculum.world(109, 9)[0], 1500)
        pt = a.pass_[RIDDLE]
        self.assertIsNotNone(pt.rite)
        self.assertIn(pt.rite, pt.hyps)
        self.assertIsNotNone(pt.gain_model())

    def test_ways(self):
        """Пути «ИЛИ» (шаг 4.67): C++ = Python в мире уровня 17, и гипотеза путей
        компилируется в ядро (а не отдаёт модель Python)."""
        from asi import curriculum
        from asi.agents.envs import RIDDLE
        from asi.arena import live
        cfg = dict(CUR, ways=True)
        # мир 205 (до поколения 53 — 204: там путь теперь находится позже)
        self.same_all([(cfg, lambda: curriculum.world(205, 17)[0], 1500)])
        a = C.CausalAgent(seed=205, **cfg)
        live(a, curriculum.world(205, 17)[0], 1500)
        pt = a.pass_[RIDDLE]
        self.assertIsNotNone(pt.way)
        fast = pt.fast()
        self.assertIsNotNone(fast)
        self.assertIsNotNone(plan.compile([(pt.way, 0.0, {})], 0.5, 1.0))
        for dt in range(0, 30):
            ctx = dict(a._context(RIDDLE), t=a.now + dt)
            want = pt.predict(frozenset(), ctx=ctx)
            got = plan.predict(fast, frozenset(), ctx["t"], ctx["tries"], ctx["last"], ctx.get("counts"),
                               RIDDLE, 0, False)
            self.assertEqual((got[0], bool(got[1])), (want[0], bool(want[1])))

    def test_predict_matches(self):
        """Предсказание двери и ожидаемые биты на C++ = Python на множестве ситуаций."""
        a = C.CausalAgent(seed=7, **CUR)
        env = exam.world(1004)[0]
        from asi.arena import live
        live(a, env, 800)
        from asi.agents.envs import RIDDLE
        pt = a.pass_[RIDDLE]
        fast = pt.fast()
        self.assertIsNotNone(fast)
        for dt in range(0, 30):
            for tries in (0, 1, 5):
                ctx = dict(a._context(RIDDLE), t=a.now + dt, tries=tries)
                for inv in (frozenset(), frozenset({4})):
                    want = pt.predict(inv, ctx=ctx)
                    got = plan.predict(fast, inv, ctx["t"], tries, ctx["last"], ctx.get("counts"),
                                       RIDDLE, 0, False)
                    self.assertEqual((got[0], bool(got[1])), (want[0], bool(want[1])))
                    fast_ig = pt.info_gain(inv, ctx=ctx)
                    keep, N.plan = N.plan, None
                    try:
                        self.assertEqual(fast_ig, pt.info_gain(inv, ctx=ctx))   # биты — до бита
                    finally:
                        N.plan = keep

    def test_arith(self):
        """Выражения над счётом (шаг 6.2, arith=3): жизнь на C++ = Python в мирах с законами вне
        прежнего языка, и прогноз модели с такими частями — до бита."""
        from asi import general
        cases = [(dict(CUR, arith=3), (lambda s=s: general.world(s, general.rules(s)[1])), 500)
                 for s in (4000, 4003)]
        self.same_all(cases)
        a = C.CausalAgent(seed=7, **dict(CUR, arith=3))
        env = general.world(4001, general.rules(4001)[1])
        from asi.arena import live
        live(a, env, 1200)
        from asi.agents.envs import RIDDLE
        pt = a.pass_[RIDDLE]
        pt = getattr(pt, "habit", pt)
        names = [n for n in pt.hyps if isinstance(n, tuple) and n[0] in ("prog", "all")
                 and ("lin" in str(n) or "nz" in str(n))]
        self.assertTrue(names)                   # изобрёл или собрал в ритуал части над счётом
        fast = pt.fast()
        self.assertIsNotNone(fast)
        for dt in range(0, 20):
            ctx = dict(a._context(RIDDLE), t=a.now + dt)
            for extra in ({}, {exam.MARKS[0]: 2}, {exam.MARKS[1]: 1, exam.MARKS[2]: 3}):
                ctx["counts"] = {**(ctx.get("counts") or {}), **extra}
                inv = frozenset()
                want = pt.predict(inv, ctx=ctx)
                got = plan.predict(fast, inv, ctx["t"], ctx["tries"], ctx["last"], ctx.get("counts"),
                                   RIDDLE, 0, False)
                self.assertEqual((got[0], bool(got[1])), (want[0], bool(want[1])))

    def test_wide_and(self):
        """«И» из 5 и 6 частей (уровни 10–13 учебного плана): код в 128 бит, C++ = Python
        (до 4.37 ядро на такой склейке отдавало всю модель Python)."""
        import random
        from asi.agents.grid import BUTTON, BUTTON2
        from asi.agents.hypotheses import Passability
        p = Passability(periods=14, events=True, compose=True, grammar=True)
        p.timed = True
        five = ("and", ("and", ("and", ("and", ("t", 12), ("since", BUTTON, 14)), ("count", BUTTON2, 2)), 4),
                ("order", BUTTON))
        for n in (five, ("and", five, 5)):
            p.add_item(n)
        rng = random.Random(1)
        ctxs = [{"t": i * 3, "last": {BUTTON: rng.randrange(i * 3 + 1), 20: rng.randrange(i * 3 + 1)},
                 "tries": i % 4, "me": 20, "counts": {BUTTON2: rng.randrange(3)}} for i in range(300)]
        invs = [frozenset({4}) if rng.random() < 0.5 else frozenset() for _ in ctxs]
        for inv, ctx in list(zip(invs, ctxs))[:200]:
            p.learn(inv, rng.random() < 0.3, ctx)
        fast = p.fast()
        self.assertIsNotNone(fast)
        for inv, ctx in zip(invs[200:], ctxs[200:]):
            want = p.predict(inv, ctx=ctx)
            got = plan.predict(fast, inv, ctx["t"], ctx["tries"], ctx["last"], ctx["counts"], 20, 0, False)
            self.assertEqual((got[0], bool(got[1])), (want[0], bool(want[1])))

    def test_odd_keys_fall_back(self):
        """Ключ-не-число в словаре событий: ядро не гадает, а отдаёт None (считает Python)."""
        fast = plan.compile([(("since", 11, 16), 0.0, {}), (None, 0.0, {})], 0.5, 1.0)
        self.assertIsNotNone(fast)
        self.assertIsNotNone(plan.predict(fast, frozenset(), 5, 0, {11: 2}, None, 7, 0, False))
        self.assertIsNone(plan.predict(fast, frozenset(), 5, 0, {"x": 2, 11: 2}, None, 7, 0, False))
        self.assertIsNone(plan.scan(fast, frozenset(), 5, 0, {11: 2}, {11: "a"}, 7, 4, False))

    def test_bad_name_no_leak(self):
        """Имя, которое ядро не умеет разобрать: None, и взятые ссылки отданы (ревизия 4.25)."""
        import sys
        cell = object()
        before = sys.getrefcount(cell)
        for _ in range(100):
            self.assertIsNone(plan.compile([(("since", cell, "x"), 0.0, {})], 1.0, 1.0))
            self.assertIsNone(plan.compile([(("after", cell, cell, 1, 2), 0.0, {})], 1.0, 1.0))
        self.assertEqual(sys.getrefcount(cell), before)


if __name__ == "__main__":
    unittest.main()
