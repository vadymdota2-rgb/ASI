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

    def test_saved_state_matches_constitution(self):
        st = improve.load()
        self.assertEqual(st["fingerprint"], improve.fingerprint())
        self.assertNotIn("constitution", st["config"])


if __name__ == "__main__":
    unittest.main()
