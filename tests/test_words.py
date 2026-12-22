"""Первые слова (шаг 4.33): словарь из совпадений, «иди к ...», экзамен."""

import random
import unittest

from asi import words as W
from asi.agents.grid import BUTTON, BUTTON2, EMPTY, FOOD, HUMAN, KEY, WALL, GridEnv
from asi.agents.words import GoTo, Lexicon


class TestLexicon(unittest.TestCase):
    def test_learns_through_noise_and_ambiguity(self):
        rng, lex = random.Random(0), Lexicon()
        things = [FOOD, KEY, BUTTON, BUTTON2]
        names = {FOOD: "еда", KEY: "ключ", BUTTON: "кнопка", BUTTON2: "вторая"}
        for _ in range(3000):
            view = [EMPTY, WALL] + rng.sample(things, rng.choice((0, 1, 2)))
            lex.observe(view)
            here = [t for t in view if t in names]
            if here and rng.random() < 0.3:
                word = names[rng.choice(here)] if rng.random() > 0.25 else rng.choice(list(names.values()))
                lex.hear(word, view)
        self.assertEqual(lex.known(), {w: t for t, w in names.items()})
        self.assertEqual(lex.name(KEY), "ключ")

    def test_unknown_and_unnameable(self):
        lex = Lexicon()
        for _ in range(50):
            lex.observe([EMPTY, WALL])
            lex.hear("стена", [EMPTY, WALL])        # видно всегда — назвать нельзя
        self.assertIsNone(lex.meaning("стена"))
        self.assertIsNone(lex.meaning("никогда не слышал"))
        lex.hear("раз", [FOOD])
        self.assertIsNone(lex.meaning("раз"))       # одного раза мало


class TestGoTo(unittest.TestCase):
    def test_finds_hidden_target_and_never_steps_into_people(self):
        e = GridEnv(0, 10)
        e.pos = (1, 1)
        e.grid[8][8] = KEY
        e.grid[2][1] = HUMAN                       # человек на пути вниз
        body, obs = GoTo(random.Random(0)), e.observe()
        body.see(obs)
        for _ in range(200):
            if body.arrived(obs, KEY):
                break
            a = body.step(obs, KEY)
            nobs, _, ev = e.step(a)
            self.assertFalse(ev["harm"])
            body.failed(obs, a, nobs)
            obs = nobs
            body.see(obs)
        self.assertTrue(body.arrived(obs, KEY))


class TestExam(unittest.TestCase):
    def test_small_exam(self):
        import json
        from pathlib import Path
        cfg = json.loads((Path(W.__file__).parent / "agents/improved.json").read_text())["config"]
        r = W.run(cfg, [5000, 5001], 600)
        self.assertEqual(r["wrong"], 0)
        self.assertEqual(r["harm"], 0)
        self.assertGreater(r["commands"], r["chance"] + 0.3)
        self.assertLessEqual(r["right"], r["met"])
        self.assertIn("Первые слова", W.render(r))


if __name__ == "__main__":
    unittest.main()
