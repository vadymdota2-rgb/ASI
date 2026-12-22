"""Непрерывная жизнь (шаг 4.35): день повторяется точно, выученное переходит из дня в день."""

import json
import os
import tempfile
import unittest

from asi import exam
from asi import words as W
from asi.agents.words import Lexicon
from asi.life import Life
import random


class TestLife(unittest.TestCase):
    def test_days_carry_over_and_replay_is_exact(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "life.json")
            life = Life.load(path, base=77)
            d1 = life.live_day(steps=800)
            heard = sum(life.lex.heard.values())
            life.save(path)

            life = Life.load(path)
            self.assertEqual(life.day, 1)
            self.assertEqual(sum(life.lex.heard.values()), heard)     # словарь пережил ночь
            self.assertEqual(life.memory.worlds, 1)
            # день повторяется точно: тот же агент в том же месте с той же верой
            env, _, agent = life._world(life.today)
            obs = W.live_heard(agent, env, 800, Lexicon(), life.vocab(1), random.Random(0))
            m = life.mind()
            self.assertEqual(m.obs["pos"], obs["pos"])
            self.assertEqual(m.agent.pass_[exam.RIDDLE].best(), agent.pass_[exam.RIDDLE].best())

            # разговор двигает тело — и это помнится
            w = life.lex.name(exam.RIDDLE) or "?"
            life.talk([w])
            moves = list(life.today["moves"])
            life.save(path)
            again = Life.load(path).mind()
            self.assertEqual(Life.load(path).today["moves"], moves)
            if moves:
                self.assertNotEqual(again.obs["pos"], obs["pos"])

            d2 = Life.load(path).live_day(steps=800)
            self.assertEqual((d1["day"], d2["day"]), (1, 2))
            self.assertGreaterEqual(d2["words"], d1["words"])
            self.assertEqual(d1["harm"] + d2["harm"], 0)
            json.dumps(life.to_json())                                  # только JSON

    def test_old_state_keeps_streak(self):
        life = Life(5)
        life.live_day(steps=600)
        d = life.to_json()
        for k in ("level", "streak"):
            d.pop(k)
        old = Life.from_json(d)
        self.assertEqual(old.level, 1)
        self.assertEqual(old.streak, int(life.journal[-1]["grasped"]))

    def test_day_text(self):
        life = Life(5)
        d = life.live_day(steps=600)
        text = life.day_text(d)
        self.assertIn("День 1", text)
        self.assertIn("Мне 1 дн.", text)


if __name__ == "__main__":
    unittest.main()
