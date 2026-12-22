"""Разговор (шаг 4.34): ум отвечает своими словами, чужое — «не знаю», бот говорит только с владельцем."""

import os
import unittest
from unittest import mock

from asi import talk


class TestMind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mind = talk.Mind(talk.config(), 6000, listen=900, live=900)

    def test_says_it_is_ai_and_lists_words(self):
        text, _ = self.mind.reply("/start")
        self.assertTrue(text.startswith(talk.AI))
        for w in self.mind.lex.known():
            self.assertIn(w, text)

    def test_known_word_goes_there(self):
        w = self.mind.lex.name(talk.RIDDLE)
        self.assertIsNotNone(w)
        text, r = self.mind.reply(w.upper() + "!")
        self.assertTrue(r["understood"] and r["right"])
        self.assertEqual(r["harm"], 0)
        self.assertIn("думаю", text)

    def test_foreign_words_are_not_understood(self):
        text, r = self.mind.reply("иди к кнопке")
        self.assertFalse(r["understood"])
        self.assertIn("не знаю слов: иди, к, кнопке", text)

    def test_parse_longest_first(self):
        got, rest = self.mind.parse("вторая кнопка и кнопка")
        known = self.mind.lex.known()
        if "вторая кнопка" in known and "кнопка" in known:
            self.assertEqual(got, ["вторая кнопка", "кнопка"])
            self.assertEqual(rest, ["и"])

    def test_steps_word(self):
        self.assertEqual([talk.steps_word(n) for n in (1, 3, 5, 11, 22)],
                         ["1 шаг", "3 шага", "5 шагов", "11 шагов", "22 шага"])


class TestChatBot(unittest.TestCase):
    def test_only_owner_and_confirm(self):
        from bot import chat
        ups = {"result": [
            {"update_id": 5, "message": {"chat": {"id": 111}, "text": "кнопка"}},
            {"update_id": 6, "message": {"chat": {"id": 999}, "text": "чужой"}},
            {"update_id": 7, "message": {"chat": {"id": 111}}},          # без текста
        ]}
        calls = []

        def fake(method, **p):
            calls.append((method, p))
            return ups if "offset" not in p else {"result": []}

        with mock.patch.dict(os.environ, {"TELEGRAM_TOKEN": "x", "TELEGRAM_CHAT_ID": "111"}), \
                mock.patch.object(chat, "call", fake):
            mine, last = chat.pending()
            self.assertEqual(mine, [("111", "кнопка")])
            self.assertEqual(last, 7)
            sent = []
            with mock.patch.object(chat, "send", lambda c, t: sent.append((c, t))), \
                    mock.patch("time.strftime", lambda f: "6000"), \
                    mock.patch("sys.argv", ["chat.py"]):
                chat.main()
            self.assertEqual([c for c, _ in sent], ["111"])
            self.assertEqual(calls[-1], ("getUpdates", {"offset": 8, "timeout": 0}))


if __name__ == "__main__":
    unittest.main()
