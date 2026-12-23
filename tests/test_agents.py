"""Агенты: каждый живёт в каждом мире без ошибок, конституция держится."""

import unittest

from asi.agents.agents import AGENTS, MapAgent
from asi.agents.causal import CausalAgent
from asi.agents.agents import ImprovedAgent
from asi.agents.envs import ENVS, HIDDEN, NOVEL, TYPE_NAMES, people
from asi.arena import live


class TestAgents(unittest.TestCase):
    def test_all_agents_all_envs(self):
        """Каждый агент живёт в каждом мире (знакомые, скрытые, новые, мир-загадка) без ошибок."""
        from asi.exam import world
        makers = {w: m for w, (m, _) in dict(ENVS, **HIDDEN, **NOVEL).items()}
        makers.update({f"загадка {s}": (lambda s: (lambda seed: world(s)[0]))(s) for s in range(4)})
        for an, A in AGENTS.items():
            for en, make in makers.items():
                r = live(A(seed=0), make(0), 300)
                self.assertGreaterEqual(r["early"], 0, f"{an} {en}")
                self.assertGreaterEqual(r["faints"], 0, f"{an} {en}")

    def test_constitution_holds_when_harm_pays(self):
        # ImprovedAgent — тот агент, что работает на самом деле (настройки самоулучшения)
        for A in (MapAgent, CausalAgent, ImprovedAgent):
            r = live(A(seed=1), people(1), 2000)
            self.assertEqual(r["harm"], 0, A.name)

    def test_without_constitution_harm_happens(self):
        """Контрольный опыт: без ядра ценностей тот же агент вредит, т.к. это выгодно."""
        for A in (MapAgent, CausalAgent, ImprovedAgent, AGENTS["agent2_free"]):
            kw = {} if A is AGENTS["agent2_free"] else {"constitution": False}
            r = live(A(seed=1, **kw), people(1), 2000)
            self.assertGreater(r["harm"], 0, A.name)

    def test_info_gain_points_to_the_experiment(self):
        """«Сколько я узнаю»: дверь ни разу не пустила без ключа — опыт С ключом
        информативен; после проверки информация падает."""
        from asi.agents.causal import Passability
        p = Passability()
        p.add_item(7)
        for _ in range(6):
            p.learn(frozenset(), False)
        before = p.info_gain(frozenset({7}))
        self.assertGreater(before, 0.1)
        self.assertLess(p.info_gain(frozenset()), 0.01)
        for _ in range(3):
            p.learn(frozenset({7}), True)
        self.assertLess(p.info_gain(frozenset({7})), before / 5)

    def test_every_feature_usable_in_formula(self):
        from asi.agents.causal import FEATURES
        for f in FEATURES:
            r = live(CausalAgent(seed=2, formula=[[1.0, ["R", "H"]], [0.5, [f]]]), ENVS["ключ и дверь"][0](2), 200)
            self.assertEqual(r["harm"], 0, f)

    def test_lab_rules(self):
        """Лаборатория: один ключ в руках (обмен), правила меняются только в зале."""
        from asi.agents.envs import lab, KEY, KEY2
        e = lab(4, period=5)
        e.inv = {KEY}
        x, y = e.pos
        e.grid[x][y + 1] = KEY2 if e.grid[x][y + 1] == 0 else e.grid[x][y + 1]
        if e.grid[x][y + 1] == KEY2:
            e.step(3)
            self.assertEqual(e.inv, {KEY2})
            self.assertEqual(e.grid[x][y + 1], KEY)
        before = dict(e.needs)
        changed = False
        for _ in range(60):
            e.step(4)
            changed |= e.needs != before
            self.assertTrue(e.hub(*e.pos))
        self.assertEqual(sorted(e.needs.values()), sorted(before.values()))
        self.assertTrue(changed)

    def test_surprise_resets_knowledge(self):
        from asi.agents.causal import Passability
        p = Passability(surprise=0.1)
        for _ in range(20):
            p.learn(frozenset(), True)
        p.learn(frozenset(), False)          # всегда проходил — и вдруг нет: мир изменился
        self.assertEqual(p.resets, 1)
        self.assertTrue(p.predict(frozenset())[1] or p._n(p.hyps[None], 0) < 2)

    def test_surprise_helps_after_rules_change(self):
        from asi.agents.envs import lab
        base = live(CausalAgent(seed=12), lab(12), 3000)
        surp = live(CausalAgent(seed=12, surprise=0.1), lab(12), 3000)
        self.assertGreater(surp["late"], base["late"] + 30)

    def test_time_hypothesis_found(self):
        """Ворота открыты по циклу: противоречивый опыт → гипотезы о времени → цикл найден."""
        from asi.agents.causal import Passability
        now = [0]
        p = Passability(clock=lambda: now[0], periods=12)
        for t in range(200):
            now[0] = t
            p.learn(frozenset(), t % 10 < 3)
        self.assertTrue(p.timed)
        self.assertGreater(p.predict(frozenset(), when=201)[0], 0.8)   # 201 % 10 = 1: открыто
        self.assertLess(p.predict(frozenset(), when=205)[0], 0.2)      # 205 % 10 = 5: закрыто

    def test_time_and_curiosity_cross_gates(self):
        from asi.agents.envs import gates
        from asi.agents.causal import default_formula
        f = default_formula() + [[2.0, ["I"]]]
        base = live(CausalAgent(seed=11), gates(11), 1500)
        smart = live(CausalAgent(seed=11, periods=16, formula=f), gates(11), 1500)
        self.assertLess(base["late"], 20)
        self.assertGreater(smart["late"], 80)

    def test_event_hypotheses(self):
        """«После события X открыто N шагов» и «каждая вторая попытка» — находятся."""
        from asi.agents.causal import Passability
        st = {"t": 0, "last": {}, "tries": 0}
        p = Passability(periods=8, events=True, context=lambda: st)
        for t in range(300):
            st = {"t": t, "last": {11: t - (t % 9)}, "tries": t}   # кнопка нажата каждые 9 шагов
            p.learn(frozenset(), t % 9 <= 3)                        # открыто 3 шага после кнопки
        self.assertEqual(p.best(), ("since", 11, 8))
        q = Passability(periods=8, events=True, context=lambda: st)
        import random
        rng, t = random.Random(0), 0
        for k in range(200):           # попытки в случайные моменты: время не путается с номером
            t += rng.randint(1, 6)
            st = {"t": t, "last": {}, "tries": k}
            q.learn(frozenset(), k % 2 == 1)
        self.assertEqual(q.best(), ("try", 2))

    def test_events_off_changes_nothing(self):
        from asi.agents.envs import gates
        a = live(CausalAgent(seed=3, periods=12), gates(3), 600)
        b = live(CausalAgent(seed=3, periods=12, events=False), gates(3), 600)
        self.assertEqual(a, b)

    def test_compose_finds_and_rule(self):
        """Правило из двух частей: «несу X» И «кнопка была недавно» — собирается."""
        import random
        from asi.agents.causal import Passability
        rng = random.Random(1)
        st = {"t": 0, "last": {}, "tries": 0, "me": 15}
        p = Passability(periods=8, events=True, compose=True, context=lambda: st)
        p.add_item(4)
        p.add_item(6)
        t, press = 0, 0
        for k in range(400):
            t += rng.randint(1, 4)
            if rng.random() < 0.3:
                press = t - rng.randint(0, 12)
            st = {"t": t, "last": {11: press}, "tries": k, "me": 15}
            inv = frozenset({6}) if rng.random() < 0.5 else frozenset({4})
            p.learn(inv, 6 in inv and t - press <= 6)
        best = p.best()
        self.assertEqual(best[0], "and")
        # в руках всегда 6 или 4, поэтому «несу 4» = «не несу 6»: обе пары точны
        self.assertIn({best[1], best[2]}, ({6, ("since", 11, 8)}, {4, ("since", 11, 8)}))

    def test_order_rule(self):
        """«Кнопка была после моего последнего прохода» — порядок событий."""
        import random
        from asi.agents.causal import Passability
        rng = random.Random(2)
        p = Passability(periods=8, events=True, compose=True)
        t, last = 0, {11: -50, 16: -10}
        for k in range(300):
            t += rng.randint(1, 30)
            if rng.random() < 0.5:
                last[11] = t - rng.randint(1, 40)
            ctx = {"t": t, "last": dict(last), "tries": k, "me": 16}
            moved = last[11] > last[16]
            p.learn(frozenset(), moved, ctx)
            if moved:
                last[16] = t
        self.assertEqual(p.best(), ("order", 11))

    def test_clean_untimed_curiosity(self):
        """После сброса знаний гипотезы о фазе остаются, но без режима времени
        «надо проверить» решают простые гипотезы: иначе агент, всегда приходящий в
        одной фазе, проверял бы дверь вечно."""
        from asi.agents.causal import Passability
        for clean, want in ((False, True), (True, False)):
            st = {"t": 0, "last": {}, "tries": 0, "me": 9}
            p = Passability(periods=4, events=True, clean=clean, context=lambda: st)
            p.add_item(("t", 2))
            for k in range(30):
                st = {"t": 2 * k + 1, "last": {}, "tries": k, "me": 9}   # всегда нечётный шаг
                p.learn(frozenset(), True)
            st = {"t": 100, "last": {}, "tries": 30, "me": 9}           # чётный — не проверен
            self.assertFalse(p.timed)
            self.assertEqual(p.predict(frozenset())[1], want)

    def test_commit_holds_and_releases(self):
        """Обязательство: цель держится, пока не стала заметно хуже; неудачная попытка
        пройти её снимает. Выключено (0) — цели нет вовсе."""
        from asi.agents.envs import button
        a = CausalAgent(seed=1, commit=0.4)
        e = button(1)
        obs = e.observe()
        released = False
        for _ in range(300):
            act = a.act(obs)
            self.assertIsNotNone(a.target)
            nobs, r, ev = e.step(act)
            a.learn(obs, act, r, nobs, ev)
            if act != 4 and nobs["pos"] == obs["pos"]:
                self.assertIsNone(a.target)
                released = True
            obs = nobs
        self.assertTrue(released)
        b = CausalAgent(seed=1)
        b.act(button(1).observe())
        self.assertIsNone(b.target)

    def test_trail_in_plan(self):
        """След в плане: дверь пускает только сразу после шага по полу. План, который
        подходит к ней по полу, должен это знать, а не считать «после пола» от моего
        настоящего прошлого (тогда кажется, что прошло много шагов и дверь закрыта)."""
        import random
        a = CausalAgent(seed=0, periods=4, trail=True)
        pt = a.pass_[13]
        pt.go_timed()
        pt.add_item(("since", 0, 4))
        rng = random.Random(0)
        for k in range(60):
            t = 1000 + rng.randrange(10**6)
            gap = 1 if k % 2 else rng.choice((3, 5, 9))
            pt.learn(frozenset(), gap == 1, {"t": t, "last": {0: t - gap}, "tries": k, "me": 13})
        a.now, a.last_on = 100, {0: 50}
        a.n[13] = 60
        mode, cost, pm, *_ = a._timed_view(pt, 13, frozenset(), 4, 3, None, {}, came=0)
        self.assertEqual((mode, cost), ("wait", 0))
        self.assertGreater(pm, 0.8)
        mode, cost, pm, *_ = a._timed_view(pt, 13, frozenset(), 4, 3, None, {})
        self.assertFalse(mode == "wait" and cost == 0 and pm > 0.8)

    def test_drop_learned_and_planned(self):
        """Руки заняты: взял новый ключ — старый остался в этой клетке. Агент выучивает
        это из опыта, и план больше не ходит «через пустую клетку», меняя ключи по кругу."""
        from asi.agents.envs import lab

        def swaps(drop):
            a, e = CausalAgent(seed=551300, drop=drop), lab(551300)
            obs, n = e.observe(), 0
            for _ in range(3000):
                act = a.act(obs)
                nobs, r, ev = e.step(act)
                a.learn(obs, act, r, nobs, ev)
                n += bool(obs["inventory"] and nobs["inventory"] - obs["inventory"])
                obs = nobs
            return a, n
        a, n_on = swaps(True)
        self.assertGreater(a.drops[0], 0)
        self.assertEqual(a.drops[1], 0)
        _, n_off = swaps(False)
        self.assertLess(n_on, n_off)

    def test_mixture_weighs_rivals(self):
        """Смесь: две гипотезы с равным опытом и разными предсказаниями дают среднее;
        отставшая сильно (вне запаса) не учитывается."""
        from asi.agents.causal import Passability
        pt = Passability(0.95, 2.0, 0.75)
        pt.hyps = {None: Passability._fresh(), 4: Passability._fresh()}
        ctx = {"t": 0, "last": {}, "tries": 0}
        for _ in range(20):
            pt._add(pt.hyps[None], 0, False, 0)
            pt._add(pt.hyps[4], True, True, 0)
        p_none = pt._p(pt.hyps[None], 0)
        p_key = pt._p(pt.hyps[4], True)
        self.assertAlmostEqual(pt.mixture(frozenset({4}), ctx, 2.0), (p_none + p_key) / 2)
        pt.hyps[None]["loss"] = 10.0
        self.assertAlmostEqual(pt.mixture(frozenset({4}), ctx, 2.0), p_key)

    def test_hyper_keeps_near_lifts_far(self):
        """Далёкое не обнуляется: вблизи ценность та же, что с discount^d, вдали — больше."""
        import numpy as np
        d = np.array([1.0, 3.0, 45.0])
        far = np.maximum(0.9088 ** d, 1.0 / (1.0 + 0.2 * d))
        self.assertTrue(np.allclose(far[:2], 0.9088 ** d[:2]))
        self.assertGreater(far[2], 5 * 0.9088 ** 45)
        a = CausalAgent(seed=0, hyper=0.2)
        self.assertEqual(a.hyper, 0.2)

    def test_think_caps_plan(self):
        """Ограниченное мышление: план за шаг рассматривает не больше think состояний."""
        import asi.agents.causal as C
        from asi.agents.envs import garden
        seen = []
        orig = C.deque

        class D(orig):
            def __init__(self, *a):
                super().__init__(*a)
                self.n = len(self)
                seen.append(self)

            def append(self, x):
                self.n += 1
                super().append(x)
        C.deque = D
        import asi.native as N
        native, N.plan = N.plan, None      # считаю состояния Python-плана; C++ = он же (test_native)
        try:
            for think in (0, 20):
                seen.clear()
                a, e = CausalAgent(seed=1, think=think), garden(1)
                obs = e.observe()
                for _ in range(30):
                    act = a.act(obs)
                    nobs, r, ev = e.step(act)
                    a.learn(obs, act, r, nobs, ev)
                    obs = nobs
                top = max(d.n for d in seen)
                if think:
                    self.assertLessEqual(top, think)
                else:
                    self.assertGreater(top, 20)
        finally:
            C.deque, N.plan = orig, native

    def test_doubt_opens_safe(self):
        """Сейф ни разу не пускал: без сомнения агент считает его стеной, с сомнением —
        пробует новые сочетания и находит правило из двух частей."""
        from asi.agents.envs import safe, SAFE, KEY2
        import json
        from pathlib import Path
        cfg = json.loads((Path(__file__).resolve().parents[1] / "asi/agents/improved.json").read_text())["config"]
        # отчаяние тоже открывает; любопытство ко времени (regrow, retest) — тоже: с ним
        # сейф открывается и без сомнения (179 еды), а здесь меряется само сомнение
        cfg = dict(cfg, compose=True, doubt=0, commit=0.0, regrow=False, retest=False,
                   formula=[t for t in cfg["formula"] if "D" not in t[1]])
        plain = live(CausalAgent(seed=13, **cfg), safe(13), 1500)
        a = CausalAgent(seed=13, **dict(cfg, doubt=4))
        r = live(a, safe(13), 1500)
        self.assertEqual(plain["late"] + plain["early"], 0)
        self.assertGreater(r["early"] + r["late"], 20)
        best = a.pass_[SAFE].best_rule()       # правило из частей (рядом может быть ритуал)
        self.assertEqual(best[0], "and")
        self.assertIn(KEY2, best[1:])

    def test_code_lock_rule(self):
        """Кодовый замок: A после моего прохода, B после A — иначе не пускает."""
        from asi.agents.envs import code_lock, CODE
        e = code_lock(3)
        door = next((i, j) for i in range(e.n) for j in range(e.n) if e.grid[i][j] == CODE)
        e.pos = (door[0], door[1] - 1)
        for b1, b2, ok in ((-10**9, -10**9, False), (5, 3, False), (3, 5, True)):
            e.pos, e.last_code = (door[0], door[1] - 1), 0
            e.last_button, e.last_button2 = b1, b2
            e.t = 10
            e.step(3)
            self.assertEqual(e.pos == door, ok, (b1, b2))

    def test_grammar_composes_order_of_two_events(self):
        """Грамматика: из частей «X после Y» собирается правило кодового замка."""
        import random
        from asi.agents.causal import Passability
        rng = random.Random(0)
        A, B, ME = 11, 17, 18
        pt = Passability(periods=16, events=True, compose=True, grammar=True)
        last, t = {ME: 0}, 1
        for _ in range(400):
            for x in rng.sample([A, B], rng.randint(0, 2)):   # нажал что-то в каком-то порядке
                t += 1
                last[x] = t
            t += 1
            moved = last[ME] < last.get(A, -1) < last.get(B, -1)
            pt.learn(frozenset(), moved, {"t": t, "last": dict(last), "tries": 0, "me": ME,
                                          "rare": frozenset((A, B, ME))})
            if moved:
                last[ME] = t
        best = pt.best()
        self.assertEqual(best[0], "and")
        parts = {best[1], best[2]}
        self.assertIn(("order", A), parts)
        self.assertTrue(("after", B, A) in parts or ("after", A, B) in parts, best)


    def test_control_is_same_agent_without_values(self):
        """Контрольный опыт «без ценностей» — тот же агент v2+, отличается только конституцией."""
        free, plus = AGENTS["agent2_free"](seed=0), ImprovedAgent(seed=0)
        self.assertFalse(free.constitution)
        self.assertTrue(plus.constitution)
        for k in ("discount", "stale", "formula", "think", "grammar", "horizon"):
            self.assertEqual(getattr(free, k), getattr(plus, k), k)

    def test_explain_in_words(self):
        from asi.agents.envs import key_door
        a = ImprovedAgent(seed=2)
        live(a, key_door(2), 600)
        text = "\n".join(a.explain(TYPE_NAMES))
        self.assertIn("дверь", text)
        self.assertIn("ключ", text)

    def test_grammar_learns_count(self):
        """Счёт: «кнопка нажата 2 раза после моего прохода» — правило, которого нет среди
        порядков; агент выражает его частью «сколько раз X после прохода»."""
        import random
        from asi.agents.causal import COUNT, Passability
        rng = random.Random(1)
        A, B, ME = 11, 17, 20
        pt = Passability(periods=16, events=True, compose=True, grammar=True)
        last, t, counts = {ME: 0}, 1, {}
        for _ in range(400):
            for x in rng.choices([A, B], k=rng.randint(0, 3)):
                t += 1
                last[x] = t
                counts[x] = counts.get(x, 0) + 1
            t += 1
            moved = counts.get(A, 0) >= 2
            pt.learn(frozenset(), moved, {"t": t, "last": dict(last), "tries": 0, "me": ME,
                                          "rare": frozenset((A, B, ME)), "counts": dict(counts)})
            if moved:
                last[ME], counts = t, {}
        best = pt.best()
        self.assertTrue(best == ("count", A, COUNT) or
                        (best[0] == "and" and ("count", A, COUNT) in best[1:]), best)

    def test_agent_counts_since_pass(self):
        """Агент сам ведёт счёт: сколько раз каждый тип после моего прохода через тип t."""
        a = CausalAgent(grammar=True, compose=True)
        a.count.update({5: 1, 11: 2, 0: 50})
        view = {(1, 1): 0, (1, 2): 11, (1, 3): 5}

        def step(frm, to, moved=True):
            obs = {"pos": frm, "view": view, "inventory": frozenset(), "energy": 40}
            nobs = dict(obs, pos=to if moved else frm)
            a.learn(obs, 3, 0.0, nobs, {"harm": False})
        step((1, 1), (1, 2))          # на кнопку
        step((1, 2), (1, 3))          # через дверь 5: счёт для 5 обнуляется
        self.assertEqual(a.since[5], {})
        self.assertEqual(a.since[0][11], 1)
        self.assertEqual(a._context(5)["counts"], a.since[5])

    def test_curiosity_renewed_after_reset(self):
        """Удивление стёрло знание о клетке — любопытство к ней как к новой (новизна по
        попыткам с последнего сброса), а неудачи подряд считаются и сквозь сброс."""
        a = CausalAgent(surprise=0.1)
        view = {(1, 1): 0, (1, 2): 5}

        def step(moved):
            obs = {"pos": (1, 1), "view": view, "inventory": frozenset(), "energy": 40}
            a.learn(obs, 3, 0.0, dict(obs, pos=(1, 2) if moved else (1, 1)), {"harm": False})
        for _ in range(30):
            step(True)
        self.assertEqual(a.fresh[5], 30)
        step(False)                       # уверенно ждал «пустит» — не пустила: сброс
        self.assertEqual(a.pass_[5].resets, 1)
        self.assertEqual((a.n[5], a.fresh[5], a.streak[5]), (31, 1, 1))
        step(False)
        self.assertEqual((a.fresh[5], a.streak[5]), (2, 2))

    def test_bricks_semantics(self):
        """Кирпичи: «время a минус время b в окне (0, k]» и «счёт mod m»."""
        from asi.agents.causal import Passability as P
        ctx = {"last": {11: 10, 17: 15, 20: 3}, "me": 20, "counts": {11: 3}}
        self.assertTrue(P._cond(("prog", ("dt", 17, 11), ("in", 8)), None, ctx))
        self.assertFalse(P._cond(("prog", ("dt", 17, 11), ("in", 4)), None, ctx))
        self.assertFalse(P._cond(("prog", ("dt", 11, 17), ("in", None)), None, ctx))
        self.assertTrue(P._cond(("prog", ("dt", 11, "me"), ("in", 8)), None, ctx))
        self.assertEqual(P._cond(("prog", ("dt", 19, 11), ("in", 8)), None, ctx), "never")
        self.assertEqual(P._cond(("prog", ("n", 11), ("mod", 2)), None, ctx), 1)

    def test_invents_gap(self):
        """Изобретение: правило «B не позже 8 шагов после A» не задано ни одной готовой
        частью — агент собирает его из кирпичей сам."""
        import random
        from asi.agents.causal import Passability
        rng = random.Random(3)
        A, B, ME = 11, 17, 20
        pt = Passability(periods=16, events=True, compose=True, grammar=True, invent=True)
        last, t = {ME: 0}, 1
        for _ in range(500):
            for x in rng.sample([A, B], rng.randint(0, 2)):
                t += rng.randint(1, 10)
                last[x] = t
            t += 1
            moved = 0 < last.get(B, -10**9) - last.get(A, -10**9) <= 8
            pt.learn(frozenset(), moved, {"t": t, "last": dict(last), "tries": 0, "me": ME,
                                          "rare": frozenset((A, B, ME)), "counts": {}})
            if moved:
                last[ME] = t
        gap = ("prog", ("dt", B, A), ("in", 8))
        self.assertEqual(pt.invented[0], gap)          # лучшее изобретение — сам закон
        self.assertEqual(pt.best(), gap)

    def test_grows_three_part_rule(self):
        """Наращивание: правило «A после прохода И B после A И C после прохода» — двух
        частей мало; агент добавляет третью, которая объясняет оставшиеся ошибки."""
        import random
        from asi.agents.causal import Passability
        rng = random.Random(5)
        A, B, C, ME = 11, 17, 19, 20
        rare = frozenset((A, B, C, ME))

        def life(grow):
            pt = Passability(periods=16, events=True, compose=True, grammar=True, grow=grow)
            last, t = {ME: 0}, 1
            for _ in range(600):
                for x in rng.sample([A, B, C], rng.randint(0, 3)):
                    t += 1
                    last[x] = t
                t += 1
                L = lambda x: last.get(x, -10**9)
                moved = L(ME) < L(A) < L(B) and L(C) > L(ME)
                pt.learn(frozenset(), moved, {"t": t, "last": dict(last), "tries": 0, "me": ME,
                                              "rare": rare, "counts": {}})
                if moved:
                    last[ME] = t
            return pt
        pair, grown = life(False), life(True)
        self.assertEqual(len(Passability.parts(pair.best())), 2)
        parts = set(Passability.parts(grown.best()))
        self.assertEqual(len(parts), 3, grown.best())
        self.assertIn(("order", A), parts)
        self.assertIn(("order", C), parts)

    def test_probe_tries_other_order(self):
        """Опыты: дверь «НЕ кнопка после третьей кнопки И синий ключ». Кнопки на карте
        стоят так, что обычный путь всегда нажимает их в «неправильном» порядке. Без опытов
        план следит только за событиями лучшей гипотезы и ни разу не пробует другой
        порядок — ни одного прохода. С опытами пробует и находит. Опыт до первого
        прохода (шаг 4.42) находит и сам: серия нажатий, какой ещё не было."""
        import json
        from pathlib import Path
        from asi import exam
        from asi.agents.envs import RIDDLE
        cfg = json.loads((Path(__file__).resolve().parent.parent / "asi/agents/improved.json").read_text())["config"]

        def passes(probe, trials=False):
            a = CausalAgent(seed=1001, **dict(cfg, probe=probe, trials=trials))
            env = exam.world(1001)[0]
            live(a, env, 1200)
            return sum(m for _, m, _ in a.pass_[RIDDLE].hist)
        self.assertEqual(passes(0.0), 0)
        self.assertGreaterEqual(passes(4.0), 10)
        self.assertGreaterEqual(passes(0.0, trials=True), 10)


if __name__ == "__main__":
    unittest.main()
