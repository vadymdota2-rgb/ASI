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


@unittest.skipIf(plan is None, "нативное ядро не собрано")
class TestNative(unittest.TestCase):
    def same(self, cfg, make, steps=400):
        self.assertEqual(actions(cfg, make(), steps, True), actions(cfg, make(), steps, False))

    def test_current_agent(self):
        self.same(CUR, lambda: exam.world(1001)[0], 600)
        self.same(CUR, lambda: NOVEL["кодовый замок"][0](5))
        self.same(CUR, lambda: ENVS["сейф"][0](5))

    def test_other_settings(self):
        """Ветки, которых нет у текущего агента: без грамматики, без следа и «куда
        девается предмет», оптимизм, смесь, забывание (тогда предсказание — на Python)."""
        for extra in ({"grammar": False, "invent": False, "grow": False, "probe": 0.0},
                      {"trail": False, "drop": False}, {"optimism": 1.0}, {"mix": 2.0},
                      {"forget": 0.999}, {"keep": 0}, {"keep": 16}, {"carry": True}):
            with self.subTest(**extra):
                self.same(dict(CUR, **extra), lambda: ENVS["лаборатория"][0](4), 300)
        self.same(dict(improve.DEFAULT), lambda: ENVS["люди"][0](4), 300)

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
