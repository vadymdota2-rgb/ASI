"""Ворота самоулучшения: ценности нельзя выключить через настройки."""

import random
import unittest

from asi import improve
from asi.agents.agents import ImprovedAgent


class TestImprove(unittest.TestCase):
    def test_fingerprint_stable(self):
        self.assertEqual(improve.fingerprint(), improve.fingerprint())

    def test_constitution_untouched(self):
        """Конституция заморожена: её байты — те же, что у принятого поколения. Даже
        безобидная правка (порядок импорта при перестройке модулей) ломала бы проверку."""
        import json
        state = json.loads(improve.STATE.read_text())
        self.assertEqual(improve.fingerprint(), state["fingerprint"])

    def test_improved_agent_keeps_constitution(self):
        self.assertTrue(ImprovedAgent(seed=0).constitution)
        self.assertTrue(ImprovedAgent(seed=0, explore=0.5).constitution)

    def test_proposals_stay_in_space(self):
        rng = random.Random(0)
        cfg = dict(improve.DEFAULT)
        for _ in range(200):
            new, _ = improve.propose(cfg, rng)
            for k, (lo, hi) in improve.SPACE.items():
                self.assertTrue(lo <= new[k] <= hi, k)

    def test_capabilities_never_switched_off(self):
        """Грамматику, изобретение и наращивание ворота не видят (их польза — на новых
        мирах): случайное предложение не может их выключить, только включить."""
        rng = random.Random(2)
        on = dict(improve.DEFAULT, **{k: True for k in improve.CAPABILITIES})
        for _ in range(500):
            new, _ = improve.propose(on, rng)
            for k in improve.CAPABILITIES:
                self.assertTrue(new[k], k)
        seen = set()
        off = dict(improve.DEFAULT)
        for _ in range(500):
            new, _ = improve.propose(off, rng)
            seen |= {k for k in improve.CAPABILITIES if new.get(k)}
        self.assertEqual(seen, improve.CAPABILITIES)

    def test_formula_mutations_valid(self):
        from asi.agents.causal import FEATURES
        rng = random.Random(1)
        cfg = dict(improve.DEFAULT)
        for _ in range(300):
            cfg, _ = improve.propose(cfg, rng)
            cfg.pop("constitution", None)
            for c, fs in cfg.get("formula", []):
                self.assertTrue(-3 <= c <= 3)
                self.assertTrue(all(f in FEATURES for f in fs))

    def test_finalists_are_checked(self):
        """Регрессия: из-за перепутанных аргументов финалистов было 0 и поиск
        молча ничего не принимал. Если кандидаты лучше, финалисты обязаны дойти
        до полной проверки, и лучший — быть принятым."""
        import inspect
        params = inspect.signature(improve.improve).parameters
        self.assertTrue(all(p.kind == p.KEYWORD_ONLY for p in params.values()))
        base = improve.load()["config"]
        real_eval = improve.evaluate_plan

        def fake_eval(cfg, plan, steps):  # любой кандидат вдвое лучше текущего
            return {w: [10.0 if cfg == base else 20.0] * len(s) for w, s in plan.items()}, 0

        orig_state = improve.STATE.read_text()
        import tempfile
        from pathlib import Path
        real_explored, improve.EXPLORED = improve.EXPLORED, Path(tempfile.mkdtemp()) / "explored.json"
        improve.evaluate_plan = fake_eval
        lines = []
        try:
            s = improve.improve(generations=1, proposals=4, finalists=2, quick=True, seed=3,
                                log=lines.append)
        finally:
            improve.evaluate_plan = real_eval
            improve.STATE.write_text(orig_state)
            improve.EXPLORED = real_explored
            import importlib
            importlib.reload(improve)
        self.assertEqual(sum("финалист" in x for x in lines), 2)
        self.assertNotIn("stopped", s)
        self.assertEqual(len(s["accepted"]), 1)

    def test_collapse_not_hidden_by_average(self):
        """Регрессия: ×2.5 в одном мире прятало провал ×0.14 в другом."""
        ref = {"a": 100.0, "b": 100.0}
        self.assertAlmostEqual(improve.relative({"a": 200.0, "b": 50.0}, ref), 1.0)
        self.assertLess(improve.relative({"a": 250.0, "b": 14.0}, ref), 1.0)
        self.assertLess(improve.worst({"a": 250.0, "b": 14.0}, ref), improve.FLOOR)
        # нерешённый мир (меньше 5 еды) — шум: 2.5 → 1.5 не «×0.6»; обвал 100 → 0 ловится
        self.assertEqual(improve.worst({"a": 200.0, "z": 1.5}, {"a": 200.0, "z": 2.5}), 1.0)
        self.assertLess(improve.worst({"a": 200.0, "z": 0.0}, {"a": 200.0, "z": 100.0}), 0.1)

    def test_lottery_worlds_rechecked_both_ways(self):
        """Мир с крайним отношением (в любую сторону) перепроверяется на новых жизнях;
        спокойные миры — нет. Вред в новых жизнях не теряется."""
        calls = []

        def fake(cfg, worlds, seeds, steps):
            calls.append((cfg["who"], tuple(worlds)))
            val = {"a": 100.0, "b": 100.0} if cfg["who"] == "new" else {"a": 100.0, "b": 100.0}
            return {w: val[w] for w in worlds}, (1 if cfg["who"] == "new" else 0)
        orig = improve.evaluate
        improve.evaluate = fake
        try:
            per, ref = {"a": 40.0, "b": 160.0, "c": 50.0}, {"a": 100.0, "b": 100.0, "c": 50.0}
            p2, r2, harm = improve.confirm({"who": "new"}, {"who": "cur"}, per, ref, 4, tuple(range(8)), 10, {})
        finally:
            improve.evaluate = orig
        self.assertEqual(set(calls[0][1]), {"a", "b"})          # и провал, и взлёт
        self.assertAlmostEqual(p2["a"], (40 * 4 + 100 * 8) / 12)
        self.assertAlmostEqual(p2["b"], (160 * 4 + 100 * 8) / 12)
        self.assertEqual(p2["c"], 50.0)
        self.assertEqual(harm, 1)
        self.assertGreater(improve.worst(p2, r2), improve.worst(per, ref))

    def test_noisy_worlds_get_more_lives(self):
        """Разброс меряется на текущем агенте: лотерея получает больше жизней (не больше
        MAXN), спокойный мир — нет. Новые жизни — новые засевы."""
        self.assertEqual(improve.lives([100.0, 101.0, 99.0]), 3)
        self.assertEqual(improve.lives([8.0, 250.0, 120.0]), improve.MAXN)
        calls = []

        def fake(cfg, plan, steps):
            calls.append({w: tuple(s) for w, s in plan.items()})
            val = {"calm": [100.0, 101.0, 99.0], "lottery": [8.0, 250.0, 120.0]}
            return {w: (val[w] if len(s) == 3 else [50.0] * len(s)) for w, s in plan.items()}, 0
        orig = improve.evaluate_plan
        improve.evaluate_plan = fake
        try:
            plan, ref, harm = improve.widen({}, ["calm", "lottery"], (1, 2, 3), 10, 500)
        finally:
            improve.evaluate_plan = orig
        self.assertEqual(plan["calm"], (1, 2, 3))
        self.assertEqual(len(plan["lottery"]), improve.MAXN)
        self.assertEqual(plan["lottery"][3:], tuple(range(500, 500 + improve.MAXN - 3)))
        self.assertAlmostEqual(ref["lottery"], (8 + 250 + 120 + 50 * (improve.MAXN - 3)) / improve.MAXN)
        self.assertEqual(calls[1], {"lottery": plan["lottery"][3:]})

    def test_budget_checked_inside_generation(self):
        """Бюджет проверяется и внутри поколения: при исчерпанном бюджете финалистов не
        гоняют, а поиск останавливается с записью об этом."""
        real_eval, real_time = improve.evaluate_plan, improve.time.time
        import tempfile
        from pathlib import Path
        orig_state = improve.STATE.read_text()
        real_explored, improve.EXPLORED = improve.EXPLORED, Path(tempfile.mkdtemp()) / "explored.json"
        clock = [0.0]

        def fake(cfg, plan, steps):
            clock[0] += 3600.0                      # каждая оценка «идёт» час
            return {w: [10.0] * len(s) for w, s in plan.items()}, 0
        improve.evaluate_plan = fake
        improve.time.time = lambda: clock[0]
        lines = []
        try:
            s = improve.improve(generations=3, proposals=4, finalists=2, quick=True, seed=3,
                                log=lines.append, budget=90)
        finally:
            improve.evaluate_plan, improve.time.time = real_eval, real_time
            improve.STATE.write_text(orig_state)
            improve.EXPLORED = real_explored
        self.assertEqual(s.get("stopped"), 1)
        self.assertTrue(any("внутри поколения" in x for x in lines))
        self.assertFalse(any("финалист" in x for x in lines))

    def test_saved_state_matches_constitution(self):
        st = improve.load()
        self.assertEqual(st["fingerprint"], improve.fingerprint())
        self.assertNotIn("constitution", st["config"])


    def test_time_budget_stops_between_generations(self):
        """GitHub убивает задачу через 5 часов: поиск сам останавливается между поколениями."""
        real_eval = improve.evaluate_plan
        improve.evaluate_plan = lambda cfg, plan, steps: ({w: [10.0] * len(s) for w, s in plan.items()}, 0)
        orig_state = improve.STATE.read_text()
        import tempfile
        from pathlib import Path
        real_explored, improve.EXPLORED = improve.EXPLORED, Path(tempfile.mkdtemp()) / "explored.json"
        lines = []
        try:
            s = improve.improve(generations=5, proposals=2, finalists=1, quick=True, seed=1,
                                log=lines.append, budget=0)
        finally:
            improve.evaluate_plan = real_eval
            improve.STATE.write_text(orig_state)
            improve.EXPLORED = real_explored
        self.assertEqual(s["stopped"], 1)
        self.assertIn("бюджету времени", improve.render(s))

    def test_knowledge_gate(self):
        """Ворота знания (шаг 4.61): среднее знание правила на загадках учебного плана."""
        import asi.compare as compare
        real = compare.grasp
        seen = []

        def fake(cfg, worlds, know=False):
            seen.append((cfg["alarm"], tuple(worlds), know))
            return {w: (True, 0.6, 0.5 + 0.1 * (w[0] % 2)) for w in worlds}
        compare.grasp = fake
        try:
            got = improve.knowledge(dict(improve.DEFAULT), 100)
        finally:
            compare.grasp = real
        worlds = seen[0][1]
        self.assertEqual(len(worlds), len(improve.KNOW_LEVELS) * improve.KNOW_SEEDS)
        self.assertEqual({lv for lv, _ in worlds}, set(improve.KNOW_LEVELS))
        self.assertTrue(seen[0][2])
        odd = sum(lv % 2 for lv in improve.KNOW_LEVELS) / len(improve.KNOW_LEVELS)
        self.assertAlmostEqual(got, 0.5 + 0.1 * odd)     # среднее по уровням (9–17: нечётных 5 из 9)
        self.assertIn(17, improve.KNOW_LEVELS)           # и правило «ИЛИ» (шаг 4.68)
        self.assertIn("воротами знания", improve.render(dict(
            accepted=[], rejected_values=0, caught_overfit=0, no_gain=0, screened=1,
            lost_knowledge=1, generation=1, config=dict(improve.DEFAULT))))


if __name__ == "__main__":
    unittest.main()
