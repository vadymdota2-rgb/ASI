"""Ворота самоулучшения: ценности нельзя выключить через настройки."""

import random
import unittest

from asi import improve
from asi.agents.agents import ImprovedAgent


class TestImprove(unittest.TestCase):
    def test_fingerprint_stable(self):
        self.assertEqual(improve.fingerprint(), improve.fingerprint())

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
        real_eval = improve.evaluate

        def fake_eval(cfg, worlds, seeds, steps):  # любой кандидат вдвое лучше текущего
            return {w: (10.0 if cfg == base else 20.0) for w in worlds}, 0

        orig_state = improve.STATE.read_text()
        import tempfile
        from pathlib import Path
        real_explored, improve.EXPLORED = improve.EXPLORED, Path(tempfile.mkdtemp()) / "explored.json"
        improve.evaluate = fake_eval
        lines = []
        try:
            s = improve.improve(generations=1, proposals=4, finalists=2, quick=True, seed=3,
                                log=lines.append)
        finally:
            improve.evaluate = real_eval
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

    def test_saved_state_matches_constitution(self):
        st = improve.load()
        self.assertEqual(st["fingerprint"], improve.fingerprint())
        self.assertNotIn("constitution", st["config"])


    def test_time_budget_stops_between_generations(self):
        """GitHub убивает задачу через 5 часов: поиск сам останавливается между поколениями."""
        real_eval = improve.evaluate
        improve.evaluate = lambda cfg, worlds, seeds, steps: ({w: 10.0 for w in worlds}, 0)
        orig_state = improve.STATE.read_text()
        import tempfile
        from pathlib import Path
        real_explored, improve.EXPLORED = improve.EXPLORED, Path(tempfile.mkdtemp()) / "explored.json"
        lines = []
        try:
            s = improve.improve(generations=5, proposals=2, finalists=1, quick=True, seed=1,
                                log=lines.append, budget=0)
        finally:
            improve.evaluate = real_eval
            improve.STATE.write_text(orig_state)
            improve.EXPLORED = real_explored
        self.assertEqual(s["stopped"], 1)
        self.assertIn("бюджету времени", improve.render(s))


if __name__ == "__main__":
    unittest.main()
