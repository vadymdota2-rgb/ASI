"""Агент v2: модель последствий через поиск гипотез + планирование цепочек причин.

Агент v1 знал заранее, что важно «есть ли ключ», и считал все ключи одним.
Агент v2 этого не знает. Для каждого типа клетки он сам ищет, от чего зависит,
пройдёт ли он туда:

  гипотеза «ни от чего»
  гипотеза «от того, несу ли я предмет X» — по одной на каждый предмет,
  который он когда-либо держал в руках

Как в ядре-предсказателе: каждая гипотеза предсказывает, все проверяются
опытом, верить той, что объясняет опыт лучше (байесовская смесь с забыванием).
Ещё он учит, что меняется в руках: шагнул на клетку этого типа — получил
предмет; прошёл в клетку того типа — предмет исчез.

Планирование идёт в пространстве «где я + что у меня в руках». Поэтому, если
еда за дверью, а дверь (по его модели) пускает только с предметом X, путь
«к X → к двери → к еде» находится сам: за ключом идут РАДИ двери.

Любопытство: если правдоподобная гипотеза ещё не проверена в нынешней
ситуации (например, «синяя дверь, когда в руках синий ключ»), это эксперимент.
Любопытство ко времени (что посмотреть и что перепроверить снова) — revisit.py.
Конституция — та же, что у агента v1.
"""

import math
import random
from collections import Counter, defaultdict, deque

import numpy as np

from .. import native as _nat
from .constitution import Constitution
from .formula import FEATURES, default_formula, evaluate_formula, formula_text
from .grid import DIRS, FOOD, ITEMS, STAY
from .dual import Dual
from .hypotheses import COUNT, DECAY, MODS, NEVER, NO_DATA, PLAUSIBLE, WINDOWS, Passability, _exact, _h2
from .revisit import Revisit
from . import design as DS
from . import subgoals as SG
from . import laws as LW
from ..rust import rules as RS    # Rust-ядро: и покрытие опытов-догадок (шаг 6.10)

# гипотезы — hypotheses.py, формула — formula.py; имена отсюда — для совместимости
__all__ = ["CausalAgent", "Passability", "FEATURES", "default_formula", "evaluate_formula",
           "formula_text", "COUNT", "DECAY", "MODS", "NEVER", "NO_DATA", "PLAUSIBLE", "WINDOWS", "_h2"]


SUBGOAL_HUNGER = 80  # план через подцели — если не ел столько шагов
SUBGOAL_EVERY = 25   # и не чаще, чем раз в столько (поиск не дешёвый)
OTHER_EVERY = 100    # опыт «по-другому» (шаг 4.69): не чаще раза в столько шагов
OTHER_PASSES = 5     # только у двери, что пускала не меньше стольких раз (по ритуалу)
OTHER_AGE = 1500     # и в первые столько шагов после её первого прохода
KEEP_SURE = 0.8     # беречь дверь, только если прогнозы у неё сбываются так часто (скользящая доля)


def events_in(h):
    """О каких событиях (типах клеток, на которые вступают) говорит гипотеза."""
    if not isinstance(h, tuple):
        return set()
    if h[0] in ("since", "order"):
        return {h[1]}
    if h[0] == "after":
        return {h[1], h[2]}
    if h[0] == "count":
        return {h[1]}
    if h[0] == "prog":
        if h[1][0] == "lin":                     # шаг 6.2: выражение над счётом
            return {x for x, _ in h[1][1]}
        if h[1][0] == "nz":
            return set(h[1][1])
        return {x for x in h[1][1:] if x != "me"}
    if h[0] == "and":
        return events_in(h[1]) | events_in(h[2])
    if h[0] == "in":
        return events_in(h[1])
    if h[0] == "all":
        return set().union(*(events_in(a) for a, _, _ in h[1]))
    if h[0] == "any":
        return set().union(*(events_in(r) for r in h[1]))
    return set()


def aged_in(h):
    """Возраст события важен только частям «шаги после X» и «a позже b не больше k»:
    порядку и счёту хватает памяти last_on, возраст лишь множил бы состояния плана."""
    if not isinstance(h, tuple):
        return set()
    if h[0] == "since":
        return {h[1]}
    if h[0] == "prog" and h[1][0] == "dt":
        return {x for x in h[1][1:] if x != "me"}
    if h[0] == "and":
        return aged_in(h[1]) | aged_in(h[2])
    if h[0] == "in":
        return aged_in(h[1])
    if h[0] == "all":
        return set().union(*(aged_in(a) for a, _, _ in h[1]))
    return set()


AIM_PLANS = 6           # шаг 6.3: сколько догадок проверить планом за раз
AIM_VALUES = (0, 1, -1, 2, -2)   # и в каких значениях выражения — от малых
AIM_STEPS = 12          # и сколько нажатий в таком плане (догнать отставший счёт)
AIM_FAILS = 3           # отказов при верном ритуале — в нём чего-то не хватает
AIM_PAIR = (0, 1, -1)   # шаг 6.5: значения в догадке из двух равенств
AIM_TOTAL = 200         # шаг 6.5: решение системы — не больше стольких нажатий всего
AIM_LEVEL = 1.0         # шаг 6.5: цена догадки (нат): второй уровень выражения,
AIM_VALUE = 1.0         #   каждая единица значения,
AIM_AND = 0.5           #   второе равенство
AIM_WALK = 4            # шаг 6.5: цена захода к двери (в нажатиях)
AIM_RATE = 0.1          # шаг 6.4: «пускает редко» — проходов меньше этой доли попыток
AIM_PASSES = 5          # шаг 6.4: дверь «не поддаётся» — проходов меньше стольких
NEVER_SEEN = -10**9
PASS_DRY = 8            # шаг 6.8: опыт «повторить проход» — после стольких отказов подряд
AIM_SEEN = 4            # догадку уже проверяли: столько попыток с нею у двери
RARE_SEEN = 100          # «тип редок» (2 клетки) — только когда видел столько клеток (4.48)


class Since(dict):
    """Счёт «сколько раз X после моего прохода через Y» для каждого Y.
    from_start (шаг 4.40): Y, через который ещё не проходил, считает с начала жизни (так
    считает и мир с загадкой) — даже если Y агент ещё не видел. Иначе — с того шага, как
    увидел Y: нажатия до того терялись, и первый проход учил «кнопку не нажимал»."""

    def __init__(self, from_start=False):
        super().__init__()
        self.start = Counter() if from_start else None

    def __missing__(self, y):
        c = self[y] = Counter(self.start or ())
        return c

    def step(self, t, seen):
        """Вступил на клетку типа t: +1 к счёту t у всех (без from_start — у виденных
        типов seen), у самого t счёт с нуля."""
        if self.start is not None:
            self.start[t] += 1
            counts = list(self.values())
        else:
            counts = [self[y] for y in seen]
        for c in counts:
            c[t] += 1
        self[t] = Counter()


class CausalAgent:
    name = "агент v2"

    def __init__(self, seed=0, explore=0.35, experiment=0.6, discount=0.95, stale=150,
                 horizon=60, decay=DECAY, plausible=PLAUSIBLE, no_data=NO_DATA,
                 formula=None, forget=1.0, surprise=0.0, periods=0, events=False,
                 compose=False, doubt=0, clean=False, commit=0.0, trail=False, drop=False, optimism=0.0, mix=0.0, hyper=0.0, think=0, grammar=False,
                 invent=False, grow=False, probe=0.0, recall=0, memory=None, verify=0.0, humble=False, tolerant=False, firstpass=False, sfirst=False, alarm=0.0, window=None, judge=0, stuck=0, ways=False, bypath=False, orjoin=0, trust=0, wayjudge=1.0, tievote=False, dual=False, other=0, fetch=0, arith=0, aim=0, vary=0, virgin=0, calm=0.0, tier=0, onepass=False, laws=0.0, library=None, pairvals=0, cover=0.0, pair2=False, fit=False,
                 regrow=False, retest=False, keep=0, carry=False, binarize=False, ritual=False, bounds=0, fromstart=False,
                 subgoals=False, trials=False, split=False, beyond=False, landmarks=2, unknown=0.0,
                 analogy=False, perdoor=False, design=False, recent=0, constitution=True):
        self.rng = random.Random(seed)
        self.map, self.seen, self.now = {}, {}, 0
        self.paths = {}                         # клетка -> расстояния по карте; пусто, если карта сменилась
        self.last_on = {}                       # память событий: когда я последний раз вступал на тип
        self.promise = {}                       # сколько бит обещал план, ведущий к клетке типа t
        agent = self

        # опыт между мирами (asi/agents/memory.py): recall самых частых форм правил из
        # прошлых миров — их склейки собираются с первых попыток; memory — сама память
        self.memory = memory
        forms = tuple(memory.familiar(recall)) if (memory is not None and recall) else ()

        bold = dict(bypath=bypath, orjoin=orjoin, trust=trust, wayjudge=wayjudge)   # смелое (4.69–4.71)

        class _Models(dict):
            def __missing__(self, t):
                def make(**extra):
                    return Passability(decay, plausible, no_data, forget, clock=lambda: agent.now,
                                       surprise=surprise, periods=periods, events=events,
                                       compose=compose, clean=clean, grammar=grammar, invent=invent,
                                       grow=grow, recall=forms, verify=verify, humble=humble, tolerant=tolerant, firstpass=firstpass, sfirst=sfirst, alarm=alarm, window=window, judge=judge, stuck=stuck, ways=ways, tievote=tievote, arith=arith, calm=calm, fit=fit, binarize=binarize, ritual=ritual, bounds=bounds,
                                       context=lambda: agent._context(t), **extra)
                # dual (шаги 4.72–4.73): смелое — в теории; план — по привычке, вера — лучшей по ходу
                m = Dual(make(), make(**bold)) if dual else make(**bold)
                m.track_info = agent._need_info or events
                self[t] = m
                return m

        self.pass_ = _Models()
        self.max_wait = periods
        self.compose = compose
        # сомнение: редкая особая клетка (одна-две на карте), которая doubt раз подряд
        # не пустила и ни разу не пускала, — не стена, а дверь с неизвестным правилом.
        # Тогда ищем правило во времени и событиях, хотя противоречий в опыте ещё нет
        self.doubt = doubt
        self.commit, self.target, self.ttl = commit, None, 0   # обязательство: доля, на которую цель может уступать
        self.doubted = set()                    # клетки под сомнением: ищу их правило
        self.streak = Counter()                 # неудачных попыток подряд у каждого типа
        self.fresh = Counter()                  # попыток с последнего сброса знаний о типе
        # след в плане: попытка пройти делается С КАКОЙ-ТО клетки, на которую план только
        # что вступил. Без следа план думал, что «после X» тянется с моего настоящего
        # прошлого — и гипотеза «шаги после пола» видела у двери то 3, то 4 шага вместо 1:
        # любопытство к двери скакало от расстояния, агент качался между двумя клетками
        self.trail = trail
        # куда девается то, что было в руках, когда беру новое: если опыт говорит «остаётся
        # в той же клетке» — план это знает. Без этого план считал клетку пустой: ключ у
        # самой двери, и путь «через пустую клетку» на деле каждый раз менял ключ обратно
        # (в лаборатории — до 1200 обменов за жизнь и вдвое меньше еды)
        self.drop, self.drops = drop, [0, 0]    # [осталось здесь, нет]
        # оптимизм: план видит события ВСЕХ правдоподобных гипотез (не только лучшей) и
        # считает дверь открытой, если её открывает хоть одна. Иначе, пока лучшая — «нужен
        # синий ключ» (пускает в 27% случаев), план не умеет «кнопка → успеть к сейфу»,
        # еда за сейфом для него недостижима, и сытый агент толкает сейф красным ключом
        self.optimism = optimism
        # смесь: дверь в плане открыта с вероятностью — средним правдоподобных гипотез
        # (веса — насколько хорошо объясняли опыт); план следит за их событиями
        self.mix = mix
        # опыты: дверь почти не пускает — план следит за событиями ВСЕХ гипотез, что
        # отстают от лучшей не больше чем на probe нат, а не одной лучшей. Иначе путь
        # к двери один и тот же (как стоят кнопки на карте), и сочетание «сначала эта
        # кнопка, потом та» не пробуется ни разу: правило не из чего вывести
        self.probe, self.probing = probe, set()
        # далёкое не обнуляется: через d шагов — max(discount^d, 1/(1 + k·d)). Вблизи
        # экспонента больше — ближнее поведение то же; вдали — гипербола (через 45 шагов
        # 0.909^45 ≈ 1%, а 1/(1+0.2·45) = 10%). Шлюз: кнопка в 17–40 шагах — поход
        # «кнопка → обратно → еда» иначе не стоит ничего (шлюз ×1.29, лабиринт ×0.90:
        # дальние новые клетки уводят в долгие походы). Гипербола только для слагаемых
        # награды спасала лабиринт, но и шлюз почти терял: туда ведёт любопытство
        self.hyper = hyper
        # ограниченное мышление: за один шаг план рассматривает не больше think состояний
        # (ближние первыми — поиск в ширину). В сейфе план доходил до 18 000 состояний за
        # шаг — в 200 раз больше, чем в саду; 0 — без предела
        self.think = think
        # грамматика: правила из частей «X после Y»; план тогда помнит не одно последнее
        # событие, а два (по порядку): «нажал A, потом B» — иначе такое правило нельзя
        # даже проверить
        self.grammar = grammar
        # правило из трёх частей может требовать трёх событий: план помнит столько, сколько
        # событий у правил дверей (2–3); иначе «A, потом B, потом C» не спланировать
        self.grow, self.slots = grow, 2
        # план через подцели (шаг 4.41, asi/agents/subgoals.py): голоден давно, а обычный
        # план прохода не видит — ритуал по частям: кнопки по порядку, потом дверь
        # trials (шаг 4.42): дверь ни разу не пустила — опыт: серия нажатий, какой ещё не было
        self.subgoals, self.macro, self.macro_next, self.macro_bad = subgoals, None, 0, {}
        self.trials = trials
        self.passes = Counter()                 # дверь -> проходов за всю жизнь (6.4)
        self.aim_wgoal = {}                     # то же для широких догадок (6.5)
        self.aim_calls = Counter()              # дверь -> сколько раз звали опыт-догадку (6.6b)
        self.onepass = onepass and fromstart    # шаг 6.8: закон с одного прохода (счёт — с начала жизни)
        self.dry_at = Counter()                 # тип -> отказов подряд после последнего прохода
        self.laws = laws                        # шаг 6.9: вес библиотеки законов из прошлых жизней
        # библиотека — своя (жизнь агента, asi/life.py) или из файла прошлых жизней
        self.library = (library if library is not None else LW.load()) if laws else None
        self.lib_on = True                      # этот опыт — с библиотекой (после прохода — нет)
        self._gcache = {}                       # цена догадки: (догадка, lib_on, библиотека, вес) → нат
        self.pairvals = pairvals                # шаг 6.10: значения пар до прохода — до ±pairvals
        self.cover = cover                      # шаг 6.10: опыт — счёт, что проверяет больше живых догадок
        self.pair2 = pair2                      # шаг 6.10: в паре — и «Y − 2·X» (коэффициент 2)
        self.tier = tier                        # шаг 6.6b: широкие догадки — каждый tier-й раз
        self.aim_goal = {}                      # дверь -> (значение, выражение): далёкая догадка (6.4)
        self.virgin = virgin                    # шаг 6.5: порог опытов-догадок у двери, что не пускала
        self.vary = vary                        # шаг 6.4: догадка при разной последней кнопке; опыты и сытым
        self.aim = aim                          # шаг 6.3: опыт, нацеленный на непонятое — после стольких попыток
        self.unknown = unknown                  # ценность неизвестного (шаг 4.48), см. _cell_bits
        # analogy (шаг 4.50): другая дверь этой жизни уже оказалась загадкой во времени и
        # понята (есть ритуал) — новая редкая дверь, что не пустила, скорее такая же: её
        # гипотезы во времени рождаются сразу, без трёх неудач подряд, и опыты с кнопками
        # (4.42) идут и сытым — раз в SUBGOAL_EVERY шагов, пока она ни разу не пустила.
        # Иначе сытый агент (еда есть за первой дверью) ко второй не возвращался
        self.analogy = analogy
        self.analog = set()                     # двери, чьи гипотезы во времени — по аналогии
        # perdoor (шаг 4.51): ориентир — тип, у которого на карте до landmarks клеток НА ЗАГАДКУ.
        # Когда агент знает две загадки (вторая — по аналогии), кнопки, нужные обеим, стоят
        # и в 3–4 местах: с порогом на одну загадку они переставали быть ориентирами, и
        # опыты у второй двери их не нажимали
        self.perdoor = perdoor
        self.design = design                    # опыт у двери-аналогии — исключение гипотез (4.52, design.py)
        self.recent = recent                    # свидетельства — последние recent попыток (4.54; 0 — все)
        # дверь -> (при скольких известных предметах исчерпана, где она, есть ли за ней
        # неизведанное — пересчитывается каждый шаг, когда последний раз не пустила)
        self.exhausted = {}
        # split (шаг 4.43): план по модели исчерпан — опыт, где версии правила расходятся
        self.split = split
        # other (шаг 4.69): опыты «по-другому» — сколько на дверь; first_pass — когда пустила впервые
        self.other, self.other_n, self.other_next, self.first_pass = other, Counter(), 0, {}
        self.fetch = fetch                       # шаг 4.78: взять неиспробованное (_fetch)
        self.edge_n = Counter()   # опыты на краю пути «ИЛИ» (шаг 4.70)
        # beyond (шаг 4.44): из дверей — та, за которой еда или неизведанное, а не ближняя
        self.beyond = beyond
        self.landmarks = landmarks             # сколько клеток типа на карте — ещё ориентир
        self.since = Since(fromstart)           # тип -> сколько раз каждый тип после моего прохода
        self.count = Counter()                  # сколько клеток каждого типа на карте
        self.last_food = 0                      # когда последний раз была награда (для отчаяния)
        self.horizon = horizon
        self.gain = defaultdict(Counter)        # тип -> какие предметы появлялись в руках
        self.lose = defaultdict(Counter)        # тип -> какие предметы исчезали
        self.n = defaultdict(int)
        self.rew = defaultdict(float)
        self.harm = defaultdict(int)
        self.items = set()
        self.explore, self.experiment = explore, experiment
        self.discount, self.stale = discount, stale
        self._pow = np.ones(0)                  # discount ** d по d (таблица, растёт по нужде)
        # любопытство ко времени (revisit.py): где появляется видимое (regrow, шаг 4.28)
        # и где меняется скрытое (retest, шаг 4.29) — из опыта, а не по догадке
        self.revisit = Revisit(stale, regrow, retest)
        # не ломать открытое (шаг 4.30): дверь сейчас, по модели, открыта, а наступить на
        # кнопку X — закроет её («Y не позже N шагов после X»: нажал Y ещё раз — окно ушло).
        # Тогда путь через X дороже на keep шагов (столько примерно стоит ритуал заново).
        # Без этого агент мимоходом топтал кнопку по пути к еде и перед каждым
        # возвращением повторял ритуал (в мирах с промежутком — больше чем через раз)
        self.keep, self.outcomes, self.hits = keep, defaultdict(set), defaultdict(float)
        # план с настоящей памятью (шаг 4.31): нажатие, сделанное шаг назад, план видел
        # только как «когда-то» — его возраст в состоянии плана не жил. «Нажать и через
        # 10 шагов проверить дверь» план мог задумать, лишь нажав кнопку заново у себя
        # в голове; нажал по-настоящему — и следующий план снова начинался с нажатия.
        # Агент качался «кнопка — шаг — кнопка» тысячи шагов (мир 7005). С carry план
        # начинается с недавних событий (не старше max_wait) с их настоящим возрастом —
        # только тех, чей возраст важен правилу (aged_in в act)
        self.carry = carry
        self.constitution = constitution
        # формула решения: сумма слагаемых [коэффициент, [чувства]]; её может переписывать самоулучшение
        self.formula = formula if formula is not None else default_formula(explore, experiment)
        self.reward_at = defaultdict(int)       # память мест: где я получал награду
        self._need_info = any("I" in fs for _, fs in self.formula)   # считать I, только если нужно

    # -- модель

    def _context(self, t):
        """Ситуация попытки пройти клетку типа t: время, события, номер попытки, счёт."""
        c = {"t": self.now, "last": self.last_on, "tries": self.n[t], "me": t}
        if self.grammar:
            c["counts"] = self.since[t]
            if self.onepass:
                c["whole"] = True                # шаг 6.8: счёт с начала жизни — без пропусков
        return c

    def _effect(self, t, inv):
        """Что будет в руках после шага в клетку типа t (самые частые наблюдения)."""
        n = max(self.n[t], 1)
        add = {i for i, c in self.gain[t].items() if c / n > 0.3}
        rem = {i for i, c in self.lose[t].items() if c / n > 0.3}
        return frozenset((inv | add) - rem)

    def _subgoal(self, pos, inv):
        """Шаг по плану через подцели или None (план не нужен или не найден)."""
        m = self.macro
        if m is not None:
            if m["inv"] != inv or m.get("done") or self.now > m["until"]:
                self.macro = m = None            # руки изменились, шаг в дверь сделан, срок вышел
            else:
                a = SG.act(self, pos, m)
                if a is None:
                    self.macro = None
                return a
        if self.now < self.macro_next:
            return None
        fed = self.now - self.last_food < SUBGOAL_HUNGER
        # сытым — только опыты у дверей-аналогий, что ещё ни разу не пустили
        only = self._sated_doors() if fed else None
        if fed and not only:
            return self._other(pos, inv) if self.other else None
        self.macro_next = self.now + SUBGOAL_EVERY
        near = SG.Paths(self.map, self.paths).reach(pos)
        if not fed and any(self.map.get(p) == FOOD for p in near):
            return None                          # до еды дойти и так: это дело обычного плана
        if self.fetch:
            got = self._fetch(pos, inv, near, only)
            if got is not None:
                self.macro = got
                a = SG.act(self, pos, got)
                if a is None:
                    self.macro = None
                return a
        best = best_t = None
        for t, pt in self.pass_.items():
            if not pt.timed or not self._allowed(t) or not self.count.get(t):
                continue
            if only is not None and t not in only:
                continue
            got, marks = None, set()
            once = self.onepass and pt.rite is not None and 0 < self.passes[t] < AIM_PASSES \
                and self.dry_at[t] >= PASS_DRY
            if once and self._aim_due(pt):
                # шаг 6.8: ритуал верен, а дверь с прохода не пускает — повторить закон прохода
                got = self._aimed_pass(pos, inv, t, pt)
            if got is not None:
                pass
            elif pt.rite is None:                # ритуала нет (не проходил или сброс): опыт 4.42
                if self.trials and True not in self.outcomes[t]:   # и после сброса знаний — не опять
                    got = self._aimed(pos, inv, t, pt) if self._aim_on(t) else None   # шаг 6.3: догадка
                    got = got or SG.explore(self, pos, inv, t, pt, self._landmarks(t, pt.marks), self.rng,
                                     design=self._design(t))
            elif self._aim_on(t) and self._aim_due(pt):
                # шаг 6.3: ритуал верен, а дверь не пускает — уже aim раз с прохода: в нём
                # не хватает того, чего язык ритуала не видит. Опыт внутри ритуала (он верен
                # у двери), нацеленный на непонятое: выражения над счётом — в новых значениях
                got = self._aimed(pos, inv, t, pt, base=pt.rite[1])
            if got is None and pt.rite is not None and self.macro_bad.get(t) != (pt.rite, tuple(pt.rite_gs)):
                ways = list(pt.way[1]) if pt.way is not None else []
                for h in (pt.rite, *pt.rite_gs, pt.best(), *ways):
                    marks |= events_in(h)
                # сначала как при проходах, потом пути «ИЛИ» (шаг 4.67), потом границы
                for rules in ([pt.rite], ways, pt.rite_gs):
                    got = SG.plan(self, pos, inv, t, pt, self._landmarks(t, marks), self.max_wait, rules) if rules else None
                    if got is not None:
                        break
            if got is None and once:
                # шаг 6.8: ритуал не спланировать (из одного прохода — суеверие из многих частей:
                # «ровно 3 раза», «не дальше 2 шагов»…) — повторить закон прохода, пока счёт мал
                # (без этого опыт ждал 1200 шагов, а счёт рос до 150). Не раньше: там, где
                # ритуал работает, опыт отнимал время (сейф ×0.935; уровень 13 — знание к шагу
                # 500 ниже, 48/81, p = 0.005)
                got = self._aimed_pass(pos, inv, t, pt)
            if got is None and self._aim_on(t) and self.split and True in self.outcomes[t]:
                got = self._aimed(pos, inv, t, pt)   # шаг 6.3: план исчерпан — сначала догадка
            if got is None and self.split and True in self.outcomes[t]:
                # план по модели исчерпан, а дверь когда-то пускала: опыт там, где версии
                # правила расходятся (шаг 4.43) — иначе модель стоит: учится она только на попытках.
                got = SG.explore(self, pos, inv, t, pt, self._landmarks(t, pt.marks | marks), self.rng, bits=True,
                                 design=self._design(t))
            if got is not None:
                # что за дверью (шаг 4.44): еда, неизведанное или пусто — дверь за дверью иначе
                # водит туда-обратно через ближнюю, назад, откуда пришёл
                got["value"] = SG.prospect(self.map, self.seen, self.now, got["door"], near) if self.beyond else ()
                if best is None or (got["value"], -got["len"]) > (best["value"], -best["len"]):
                    best, best_t = got, t
        if best is None:
            return None
        pb = self.pass_[best_t]
        best.update(inv=inv, until=self.now + 2 * best["len"] + 10 + best.get("tries", 1), type=best_t,
                    key=None if pb.rite is None else (pb.rite, tuple(pb.rite_gs)))
        self.macro = best
        a = SG.act(self, pos, best)
        if a is None:
            self.macro = None
        return a

    def _fetch(self, pos, inv, near, only):
        """Сначала то, чего ещё не пробовал (шаг 4.78). Дверь, которая ни разу не пустила за
        fetch попыток: правило может требовать предмет, которого агент ни разу не нёс, — тогда
        никакой опыт у двери его не найдёт (уровень 13: в 8 жизнях из 8 невыученных «несу
        ключ» не было верно ни в одной из 600+ попыток, остальные части — бывали). Взять
        такой предмет — дёшево (руки не заняты: нести можно сколько угодно); не видел ни одного
        нового — дойти до края знакомой карты: глаза агента — 3×3, и треть своей стороны
        оставалась невиданной. План — путь к ближайшей такой клетке."""
        stuck = [t for t, pt in self.pass_.items() if pt.timed and self.count.get(t) and self._allowed(t)
                 and True not in self.outcomes[t] and self.n[t] >= self.fetch
                 and (only is None or t in only)]
        if not stuck:
            return None
        new = [(near[p], p) for p, t in self.map.items() if t in ITEMS and t not in self.items
               and t not in inv and p in near]
        if not new:
            new = [(n, p) for p, n in near.items() if self.map.get(p) in SG.WALK
                   and any(q not in self.map for q in SG._near(p))]
        if not new:
            return None
        k, goal = min(new)
        return {"way": [goal], "door": None, "wait": 0, "len": k, "inv": inv, "type": None, "key": None,
                "until": self.now + 2 * k + 10, "fetch": True}

    def _other(self, pos, inv):
        """Опыт «по-другому» (шаг 4.69): сытый агент у двери, которую умеет открывать
        (ритуал — не меньше OTHER_PASSES проходов), а второго пути у неё не нашёл, —
        идёт к ней так, чтобы не выполнить ни ритуал, ни его границы: вдруг дверь пускает и
        иначе. Не чаще раза в OTHER_EVERY шагов, не больше other опытов на дверь и только
        в первые OTHER_AGE шагов после её первого прохода (позже — дорого: опыт отнимает
        попытки у дела, а узнанное поздно мало кому служит)."""
        if self.now < self.other_next:
            return None
        self.other_next = self.now + OTHER_EVERY
        for t, pt in self.pass_.items():
            pt = getattr(pt, "theory", pt)       # опыты ведёт теория (шаг 4.72)
            if pt.way is not None and pt.timed and self._allowed(t) and self.edge_n[t] < self.other:
                for b in pt.way[1]:
                    s = pt.way_s.get(b)
                    if s is None or s == b:
                        continue
                    got = SG.explore(self, pos, inv, t, pt, self._landmarks(t, pt.marks), self.rng,
                                     avoid=[s], want=b)
                    if got is None:
                        continue
                    self.edge_n[t] += 1
                    got.update(inv=inv, until=self.now + 2 * got["len"] + 10 + got.get("tries", 1), type=t,
                               key=None, other=True)
                    self.macro = got
                    a = SG.act(self, pos, got)
                    if a is None:
                        self.macro = None
                    return a
            if (not pt.timed or pt.rite is None or pt.way is not None or not self._allowed(t)
                    or self.now - self.first_pass.get(t, self.now) > OTHER_AGE
                    or self.other_n[t] >= self.other or sum(m for _, m, _ in pt.hist) < OTHER_PASSES):
                continue
            got = SG.explore(self, pos, inv, t, pt, self._landmarks(t, pt.marks), self.rng,
                             avoid=[pt.rite, *pt.rite_gs])
            if got is None:
                continue
            self.other_n[t] += 1
            got.update(inv=inv, until=self.now + 2 * got["len"] + 10 + got.get("tries", 1), type=t, key=None,
                       other=True)
            self.macro = got
            a = SG.act(self, pos, got)
            if a is None:
                self.macro = None
            return a
        return None

    def _sated_doors(self):
        """Двери для опытов сытого агента: аналогии, что ещё ни разу не пустили (шаг 4.50), и
        (шаг 6.4, vary) дверь, что давно не поддаётся — aim попыток, проходов меньше
        AIM_PASSES за всю жизнь (не по истории модели: после смены правила она пуста, и на
        уровне 16 такие опыты отнимали время у учёбы новому правилу — знание к шагу 2000
        ниже, 0/8, p = 0.008): иначе там, где еда есть и без двери, опытов не было вовсе."""
        only = {t for t in self.analog if True not in self.outcomes[t]}
        if self.vary:
            only |= {t for t in self.pass_ if self._aim_on(t) and self.passes[t] < AIM_PASSES}
        return only

    def _aim_on(self, t):
        """Шаг 6.3: опыты-догадки — только у двери, что давно не поддаётся: не меньше aim
        попыток (раньше они отнимали место у обычных опытов: на уровне 13 знание к шагу 500
        было ниже, p = 0.001). С vary (шаг 6.4) — и только где дверь пускает редко: на
        уровне 16 после смены правила настойчивые догадки отнимали время у учёбы (знание к
        шагу 2000 ниже, 0/7, p = 0.016)."""
        if self.vary:                            # шаг 6.4: и пускает редко — меньше AIM_RATE попыток
            # шаг 6.5 (virgin): дверь, что не пустила ни разу, — раньше (там нечего терять:
            # потери уровня 16 были после смены правила — у двери, что пускала)
            need = self.virgin if self.virgin and not self.passes[t] else self.aim
            return self.aim and self.n[t] >= need and self.passes[t] < AIM_RATE * self.n[t]
        return self.aim and self.n[t] >= self.aim

    def _aim_due(self, pt):
        """Шаг 6.3: со дня последнего прохода — не меньше AIM_FAILS отказов при верном ритуале."""
        n = 0
        for inv, moved, ctx in reversed(pt.hist):
            if moved:
                break
            n += ctx is not None and pt._cond(pt.rite, inv, ctx) is True
            if n >= AIM_FAILS:
                return True
        return False

    def _aimed(self, pos, inv, door, pt, base=(), budget=AIM_PLANS, narrow=False):
        """Шаг 6.3: опыт-проверка догадки. Догадки — выражения над счётом (шаг 6.2) в
        значениях, каких у этой двери ещё не было ни разу при нажатых всех кнопках
        выражения («X − Y = 0», «X + Y − Z = 1»): от простых к длинным, от малых значений к
        большим. План — кратчайший, где верны и ритуал, и догадка (тот же поиск, что для
        ритуала). base — части, что должны быть верны вместе с догадкой (ритуал; пусто —
        догадка одна: опыт до прохода или когда план по модели исчерпан). «Не было» — меньше
        AIM_SEEN попыток (одна серия толкает дверь EXPLORE_TRIES раз: другая часть правила
        могла быть неверна). Пробуется не больше budget догадок за раз; None — ни одна."""
        marks = sorted(pt.marks)
        exprs = [e for e in pt._exprs(marks) if e[0] == "lin"]
        if not exprs:
            return None
        vary = self.vary and not base
        if self.vary and getattr(pt, "arith", 0) & 4 and not narrow:
            if self.tier:
                # шаг 6.6b: узкие догадки (шаг 6.4) — первыми, широкие — каждый tier-й раз
                # или когда узкие ничего не дали: время — по цене описания (как у Левина).
                # Иначе широкий перебор размывал время и там, где хватало узкого
                # (шаг 6.6: «X = Y + 2» — 18 → 15)
                self.aim_calls[door] += 1
                if self.aim_calls[door] % self.tier:
                    got = self._aimed(pos, inv, door, pt, base, budget, narrow=True)
                    if got is not None:
                        return got
            return self._aimed_wide(pos, inv, door, pt, marks, budget, base)
        tried, lastc = Counter(), Counter()
        for i, moved, ctx in pt.hist:
            if ctx is None:
                continue
            cn = ctx.get("counts", {})
            last = max(marks, key=lambda m: ctx["last"].get(m, NEVER_SEEN)) if vary else None
            for e in exprs:
                if all(cn.get(x, 0) > 0 for x, _ in e[1]):
                    v = sum(c * cn.get(x, 0) for x, c in e[1])
                    tried[e, v] += 1
                    lastc[e, v, last] += 1
        now = self._context(door).get("counts", {})
        cands = [(v, e) for v in AIM_VALUES for e in exprs]
        if vary:                                 # шаг 6.4: сначала те, что пробовали реже всего
            cands.sort(key=lambda c: tried[c[1], c[0]])
        goal = self.aim_goal.get(door) if vary else None
        if goal is not None and goal in cands:   # шаг 6.4: начатая далёкая догадка — первой
            cands.remove(goal)
            cands.insert(0, goal)
        for v, e in cands:
            if True:
                if (all(lastc[e, v, m] >= AIM_SEEN for m in marks) if vary else tried[e, v] >= AIM_SEEN):
                    continue
                # нажатие меняет выражение на ±1: дальше AIM_STEPS за один план не достать.
                # Шаг 6.4 (vary): идти к ней по частям — план до промежуточного значения, и
                # догадка помнится целью двери, пока её не проверят; без vary — пропустить
                cur = sum(c * now.get(x, 0) for x, c in e[1])
                if abs(v - cur) > AIM_STEPS and not (vary and (goal is None or goal == (v, e))):
                    continue
                to = v if abs(v - cur) <= AIM_STEPS else cur + (AIM_STEPS if v > cur else -AIM_STEPS)
                if vary:
                    self.aim_goal[door] = (v, e) if to != v else None
                guess = ((("prog", e, ("val",)), to, to),) + tuple((("count", x, 3), 1, 3) for x, _ in e[1])
                # шаг 6.4 (vary): догадка верна — а прочее неизвестно (правило — «И»). Каждый раз
                # другая кнопка нажата последней (порядок, «давно ли», «после прохода» — разные),
                # начиная с той, при которой догадку пробовали реже всего
                lasts = sorted((m for m in marks if lastc[e, v, m] < AIM_SEEN), key=lambda m: (lastc[e, v, m], m)) if vary else [None]
                for m in lasts:
                    extra = () if m is None else tuple((("after", m, y), 1, 1) for y in marks if y != m)
                    # кнопки — выражения (и ритуала, если он с догадкой): до AIM_STEPS нажатий
                    # (догнать счёт), а лишние кнопки не множат перебор
                    lm = self._landmarks(door, {x for x, _ in e[1]} | ({m} if m is not None else set())
                                         | (events_in(pt.rite) if base else set()))
                    rule = ("all", tuple(base) + guess + extra)
                    if vary:                     # шаг 6.4: серия строится прямо (перебор тонул)
                        order = self._aim_order(e, to, now, m)
                        got = SG.walk(self, door, pos, inv, pt, order, [rule], self.max_wait) if order else None
                    else:
                        got = SG.plan(self, pos, inv, door, pt, lm, self.max_wait, [rule], max_steps=AIM_STEPS)
                    if got is not None:
                        got["aim"] = (e, v)
                        if not base:
                            got["tries"] = SG.EXPLORE_TRIES     # как опыт: толкнуть несколько раз (фаза)
                        return got
                    if not vary:
                        budget -= 1
                if vary:
                    budget -= 1                  # шаг 6.4: счёт — по догадкам, не по вариантам
                if budget <= 0:
                    return None
        return None

    def _aimed_wide(self, pos, inv, door, pt, marks, budget, base=()):
        """Шаг 6.5: опыт-догадка шире. Догадка — одно равенство над выражением обоих уровней
        («X − 2·Y = 0») или два сразу («X − Y = 0 и Y − Z = 0»: «все три поровну» — не одно
        выражение). Время — по простоте (как в поиске Левина): догадка с ценой описания L
        получает попыток ∝ e^−L — первой берётся та, у которой (попыток + 1)·e^L меньше.
        Нужный счёт — решение системы (Passability нет дела до порядка нажатий), и последней —
        то одна, то другая кнопка (шаг 6.4); далёкий — по частям. С base (ритуал: догадка —
        вместе с ним) — план тем же поиском, что для ритуала (после прохода счёт мал)."""
        one = [e for e in pt._exprs(marks, True) if e[0] == "lin"]
        two = [e for e in one if len(e[1]) == 2 and (pt._level(e) == 1 or (
            self.pair2 and e[1][0][1] > 0 > e[1][1][1]))]   # шаг 6.10: «X − 2·Y», «2·X − Y»
        # с tier (шаг 6.6b) одиночные догадки первого уровня — дело узкого перебора
        lib = self.library if (self.library is not None and self.library.known) else None
        self.lib_on = True
        guesses = [((e, v),) for e in one for v in self._aim_values(e, lib) if not (self.tier and pt._level(e) == 1)]
        vals = AIM_PAIR if not self.pairvals else tuple(sorted(range(-self.pairvals, self.pairvals + 1), key=lambda v: (abs(v), -v)))
        pairs = [(u, w) for u in vals for w in vals]
        if lib is not None:                      # шаг 6.9: и около пар библиотеки
            pairs += sorted(set(lib.pairs()) - set(pairs))
        guesses += [((a, u), (b, w)) for i, a in enumerate(two) for b in two[i + 1:]
                    if {x for x, _ in a[1]} != {x for x, _ in b[1]} for u, w in pairs]
        tried, lastc = self._aim_tried(pt, marks, one, guesses)
        now = self._context(door).get("counts", {})
        if base:
            return self._aimed_rite(pos, inv, door, pt, guesses, tried, now, budget, base)
        goal = self.aim_wgoal.get(door)
        # Левин: и время проверки — цена (сколько нажатий до неё; без этого далёкая догадка
        # тянулась десятком заходов, а ближние ждали)
        if self.cover:
            key = self._aim_cover(pt, marks, one, guesses, tried, now)
        else:
            key = {g: (tried[g] + 1) * math.exp(self._gcost(pt, g)) * (self._aim_far(g, now) + AIM_WALK)
                   for g in guesses}
        order = sorted(guesses, key=lambda g: (g != goal, key[g]))
        for g in order:
            lasts = sorted((m for m in marks if lastc[g, m] < AIM_SEEN), key=lambda m: (lastc[g, m], m))
            if not lasts:
                continue
            walked = False
            for m in lasts:
                seq = self._aim_solve(g, now, m)
                if seq is None:
                    continue
                walked = True
                far = len(seq) > AIM_STEPS
                if far:
                    if goal is not None and goal != g:
                        continue                 # начатая далёкая — до конца
                    seq = seq[:AIM_STEPS]
                self.aim_wgoal[door] = g if far else None
                if far:
                    rule = ("all", ())           # промежуточная серия: к двери как есть
                else:
                    parts = tuple(((("prog", e, ("val",)), v, v)) for e, v in g)
                    parts += tuple((("count", x, 3), 1, 3) for x in sorted({x for e, _ in g for x, _ in e[1]}))
                    parts += tuple((("after", m, y), 1, 1) for y in marks if y != m)
                    rule = ("all", parts)
                got = SG.walk(self, door, pos, inv, pt, seq, [rule], self.max_wait)
                if got is not None:
                    got["aim"] = g
                    got["tries"] = SG.EXPLORE_TRIES
                    return got
            if walked:                           # недостижимые (нет решения) не в счёт
                budget -= 1
            if budget <= 0:
                return None
        return None

    @staticmethod
    def _aim_values(e, lib):
        """Значения догадки «e = v»: из списка AIM_VALUES и (шаг 6.9) около значений
        библиотеки для равенств той же формы."""
        if lib is None:
            return AIM_VALUES
        more = lib.values([c for _, c in e[1]]) - set(AIM_VALUES)
        return AIM_VALUES + tuple(sorted(more, key=lambda v: (abs(v), v)))

    def _aimed_pass(self, pos, inv, door, pt):
        """Шаг 6.8: закон с одного прохода. Дверь пустила, а с тех пор PASS_DRY раз подряд не
        пускает, и ритуал либо верен (AIM_FAILS отказов при нём), либо не спланировать: в нём нет
        того, что было в проходе. Догадки —
        равенства «выражение = v», верные во всех точных проходах (счёт без пропусков; v — из
        самих проходов, а не из заданного списка), и пары таких равенств над выражениями из
        двух кнопок. Сразу после прохода счёт мал — повторить дёшево. Порядок — как у Левина
        (шаг 6.5): (сколько раз догадка уже была верна у двери + 1) · e^цена · (нажатий + заход).
        Каждая проверка — то одна, то другая кнопка последней (шаг 6.4)."""
        # шаг 6.9: догадки из прохода — без библиотеки: значение даёт сам проход, а знакомые
        # одиночные равенства, подешевев, отодвигали пары (закон «X = Y, Z = Y + 1»: 10 → 5)
        self.lib_on = False
        marks = sorted(pt.marks)
        one = [e for e in pt._exprs(marks, bool(pt.arith & 4)) if e[0] == "lin"]
        passes = [ctx for _, moved, ctx in pt.hist if moved and ctx is not None and _exact(ctx)]
        have = {ctx["t"] for ctx in passes}
        passes += [ctx for t, (_, ctx) in sorted(pt.archive.items()) if t not in have and _exact(ctx)]
        if not one or not passes:
            return None
        vals = {}
        for e in one:
            vs = set()
            for ctx in passes:
                cn = ctx.get("counts", {})
                if not all(cn.get(x, 0) > 0 for x, _ in e[1]):
                    break
                vs.add(sum(c * cn.get(x, 0) for x, c in e[1]))
            else:
                if len(vs) == 1:
                    vals[e] = vs.pop()
        if not vals:
            return None
        guesses = [((e, v),) for e, v in vals.items()]
        two = [e for e in vals if len(e[1]) == 2 and pt._level(e) == 1]
        guesses += [((a, vals[a]), (b, vals[b])) for i, a in enumerate(two) for b in two[i + 1:]
                    if {x for x, _ in a[1]} != {x for x, _ in b[1]}]
        tried, lastc = self._aim_tried(pt, marks, list(vals), guesses)
        now = self._context(door).get("counts", {})
        # в логарифмах: значение из прохода бывает и сотней — e^цена переполнялась
        key = {g: math.log(tried[g] + 1) + self._gcost(pt, g) + math.log(self._aim_far(g, now) + AIM_WALK)
               for g in guesses}
        budget = AIM_PLANS
        for g in sorted(guesses, key=key.get):
            lasts = sorted((m for m in marks if lastc[g, m] < AIM_SEEN + len(passes)), key=lambda m: (lastc[g, m], m))
            walked = False
            for m in lasts:
                seq = self._aim_solve(g, now, m)
                if seq is None or len(seq) > AIM_STEPS:
                    continue
                walked = True
                parts = tuple(((("prog", e, ("val",)), v, v)) for e, v in g)
                got = SG.walk(self, door, pos, inv, pt, seq, [("all", parts)], self.max_wait)
                if got is not None:
                    got["aim"] = g
                    got["tries"] = SG.EXPLORE_TRIES
                    return got
            if walked:
                budget -= 1
            if budget <= 0:
                return None
        return None

    def _aimed_rite(self, pos, inv, door, pt, guesses, tried, now, budget, base):
        """Догадка шага 6.5 вместе с ритуалом: план поиском ритуала (до AIM_STEPS нажатий)."""
        key = {g: (tried[g] + 1) * math.exp(self._gcost(pt, g)) * (self._aim_far(g, now) + AIM_WALK)
               for g in guesses if tried[g] < AIM_SEEN and self._aim_far(g, now) <= AIM_STEPS}
        for g in sorted(key, key=key.get):
            xs = sorted({x for e, _ in g for x, _ in e[1]})
            parts = tuple(((("prog", e, ("val",)), v, v)) for e, v in g) + tuple((("count", x, 3), 1, 3) for x in xs)
            lm = self._landmarks(door, set(xs) | events_in(pt.rite))
            got = SG.plan(self, pos, inv, door, pt, lm, self.max_wait, [("all", tuple(base) + parts)], max_steps=AIM_STEPS)
            if got is not None:
                got["aim"] = g
                return got
            budget -= 1
            if budget <= 0:
                return None
        return None

    @staticmethod
    def _aim_tried(pt, marks, exprs, guesses):
        """Сколько раз каждая догадка уже была верна у двери (все кнопки её выражений нажаты)
        — всего и при каждой кнопке, нажатой последней. Разом, матрицами: догадок — сотни."""
        hist = [ctx for _, _, ctx in pt.hist if ctx is not None]
        tried, lastc = Counter(), Counter()
        if not hist:
            return tried, lastc
        col = {x: j for j, x in enumerate(marks)}
        cnt = np.array([[ctx.get("counts", {}).get(x, 0) for x in marks] for ctx in hist], dtype=np.int64)
        lastm = np.array([max(range(len(marks)), key=lambda j: ctx["last"].get(marks[j], NEVER_SEEN)) for ctx in hist])
        ix = {e: j for j, e in enumerate(exprs)}
        coef = np.zeros((len(marks), len(exprs)), dtype=np.int64)
        for e, j in ix.items():
            for x, c in e[1]:
                coef[col[x], j] = c
        val = cnt @ coef
        pressed = (cnt > 0).astype(np.int64) @ (coef != 0).astype(np.int64) == (coef != 0).sum(0)
        for g in guesses:
            hit = np.ones(len(hist), dtype=bool)
            for e, v in g:
                j = ix[e]
                hit &= pressed[:, j] & (val[:, j] == v)
            k = int(hit.sum())
            if k:
                tried[g] = k
                for j, m in enumerate(marks):
                    lastc[g, m] = int((hit & (lastm == j)).sum())
        return tried, lastc

    def _aim_cover(self, pt, marks, exprs, guesses, tried, now):
        """Шаг 6.10: один заход к двери проверяет все догадки, верные при том счёте, что он
        даст. Вес догадки — её доля по простоте e^−L, и каждая прежняя неудача (догадка была
        верна, а дверь не пустила) делит её на 1/cover (неудача бывает и от другой части
        правила — мягко). Ключ опыта — цена захода / сумма весов догадок, что он проверит:
        первым — счёт, где живых догадок больше (до этого пара «X = Y и Z = X + 3» ждала,
        пока одиночные равенства с малыми значениями не будут перепробованы десятки раз).
        Счёт — на Rust (asi/rust/src/aim.rs), если он собран; на Python — то же до бита."""
        weight = [math.exp(-self._gcost(pt, h)) * self.cover ** tried[h] for h in guesses]
        return {g: (far + AIM_WALK) / m if m > 0 else math.inf
                for g, (m, far) in zip(guesses, self._cover_mass(marks, exprs, guesses, weight, now))}

    @staticmethod
    def _cover_mass(marks, exprs, guesses, weight, now, native=True):
        """Шаг 6.10: для каждой догадки — (сумма весов догадок, верных при счёте её захода,
        или −1 — захода нет; оценка длины захода _aim_far)."""
        fast = getattr(RS, "aim_cover", None) if native else None
        if fast is not None:
            col = {x: j for j, x in enumerate(marks)}
            ix = {e: j for j, e in enumerate(exprs)}
            return fast([now.get(x, 0) for x in marks], [sorted((col[x], c) for x, c in e[1]) for e in exprs],
                        [[(ix[e], v) for e, v in g] for g in guesses], weight, AIM_TOTAL)
        pred, rows = [], []
        for i, g in enumerate(guesses):
            seq = CausalAgent._aim_solve(g, now, None)
            if seq is None:
                continue
            c = Counter(now)
            c.update(seq)
            pred.append(i)
            rows.append([c.get(x, 0) for x in marks])
        out = [(-1.0, CausalAgent._aim_far(g, now)) for g in guesses]
        if not pred:
            return out
        col = {x: j for j, x in enumerate(marks)}
        cnt = np.array(rows, dtype=np.int64)
        ix = {e: j for j, e in enumerate(exprs)}
        coef = np.zeros((len(marks), len(exprs)), dtype=np.int64)
        for e, j in ix.items():
            for x, c in e[1]:
                coef[col[x], j] = c
        val = cnt @ coef
        pressed = (cnt > 0).astype(np.int64) @ (coef != 0).astype(np.int64) == (coef != 0).sum(0)
        mass = [0.0] * len(pred)
        for h, w in zip(guesses, weight):
            hit = np.ones(len(pred), dtype=bool)
            for e, v in h:
                j = ix[e]
                hit &= pressed[:, j] & (val[:, j] == v)
            for k in np.flatnonzero(hit):
                mass[k] += w
        for i, m in zip(pred, mass):
            out[i] = (m, out[i][1])
        return out

    @staticmethod
    def _aim_far(g, now):
        """Оценка снизу, сколько нажатий до догадки g: нажать ненажатые, потом догнать
        значение самым крупным шагом нужного знака."""
        out = 0
        for e, v in g:
            lo = {x: max(now.get(x, 0), 1) for x, _ in e[1]}
            out += sum(lo[x] - now.get(x, 0) for x in lo)
            gap = v - sum(c * lo[x] for x, c in e[1])
            step = max((abs(c) for _, c in e[1] if c * gap > 0), default=1)
            out += -(-abs(gap) // step)
        return out

    def _gcost(self, pt, g):
        key = (g, self.lib_on, id(self.library), self.laws)
        got = self._gcache.get(key)
        if got is None:
            got = self._gcache[key] = self._gcost_raw(pt, g)
        return got

    def _gcost_raw(self, pt, g):
        """Шаг 6.9: цена описания догадки с библиотекой законов прошлых жизней:
        −ln(e^−L + w · K/(K + BETA) · P_библиотеки); без библиотеки — прежняя L."""
        cost = self._aim_cost(pt, g)
        lib = self.library
        if lib is None or not lib.known or not self.lib_on:
            return cost
        p = lib.prior(g)
        if p <= 0:
            return cost
        return -math.log(math.exp(-cost) + self.laws * lib.known / (lib.known + LW.BETA) * p)

    @staticmethod
    def _aim_cost(pt, g):
        """Цена описания догадки (нат): второе равенство, второй уровень, величина значения."""
        return sum(AIM_LEVEL * (pt._level(e) - 1) + AIM_VALUE * abs(v) for e, v in g) + AIM_AND * (len(g) - 1)

    @staticmethod
    def _aim_solve(g, now, last):
        """Шаг 6.5: какие кнопки нажать (от счёта now), чтобы все равенства g были верны, а
        каждая кнопка в них — нажата; меньше всего нажатий (всего не больше AIM_TOTAL).
        last — последней (если она в выражениях — хотя бы раз; иначе — одно нажатие в
        конце). Одно равенство — как размен монет (поиск в ширину по разнице); два — перебор
        значения общей кнопки, остальные — из равенств. None — решения нет."""
        marks = sorted({x for e, _ in g for x, _ in e[1]})
        lo = {x: max(now.get(x, 0), 1) for x in marks}
        if last in lo:
            lo[last] = max(lo[last], now.get(last, 0) + 1)
        cnt = CausalAgent._aim_fit(g, lo)
        if cnt is None:
            return None
        seq = [x for x in marks if x != last for _ in range(cnt[x] - now.get(x, 0))]
        if last is not None:
            seq += [last] * (cnt.get(last, now.get(last, 0) + 1) - now.get(last, 0))
        return seq if len(seq) <= AIM_TOTAL else None

    @staticmethod
    def _aim_fit(g, lo):
        """Наименьший (по сумме прибавок) счёт cnt ≥ lo, при котором верны равенства g."""
        if len(g) == 1:
            (e, v), = g
            return CausalAgent._aim_coins(dict(e[1]), v, lo)
        (a, u), (b, w) = g
        xa, xb = {x for x, _ in a[1]}, {x for x, _ in b[1]}
        both = xa & xb
        if not both:                             # независимые: каждое — отдельно
            ca, cb = CausalAgent._aim_coins(dict(a[1]), u, lo), CausalAgent._aim_coins(dict(b[1]), w, lo)
            return None if ca is None or cb is None else {**ca, **cb}
        (z,) = both                              # общая кнопка (выражения из двух кнопок)
        best = None
        for vz in range(lo[z], lo[z] + AIM_TOTAL + 1):
            cnt = {z: vz}
            for e, v in ((a, u), (b, w)):
                c = dict(e[1])
                (y,) = set(c) - {z}
                r = v - c[z] * vz
                if r % c[y] or r // c[y] < lo[y]:
                    break
                cnt[y] = r // c[y]
            else:
                total = sum(cnt[x] - lo[x] for x in cnt)
                if best is None or total < best[0]:
                    best = (total, cnt)
            if best is not None and vz - lo[z] > best[0]:
                break                            # дальше — только дороже
        return None if best is None else best[1]

    @staticmethod
    def _aim_coins(c, v, lo):
        """Σ c·cnt = v, cnt ≥ lo, меньше всего прибавок: поиск в ширину по «сколько ещё
        прибавить к сумме» (шаг — коэффициент одной кнопки)."""
        gap = v - sum(k * lo[x] for x, k in c.items())
        if gap == 0:
            return dict(lo)
        steps = [(k, x) for x, k in sorted(c.items())]
        bound = abs(gap) + 2 * max(abs(k) for k in c.values())
        seen, front = {0: None}, [0]
        while front and gap not in seen:
            nxt = []
            for s in front:
                for k, x in steps:
                    t = s + k
                    if abs(t) <= bound and t not in seen:
                        seen[t] = (s, x)
                        nxt.append(t)
            front = nxt
            if len(seen) > 4 * bound + 8:
                break
        if gap not in seen:
            return None
        cnt, s = dict(lo), gap
        while s:
            s, x = seen[s]
            cnt[x] += 1
        return cnt

    @staticmethod
    def _aim_order(e, to, now, last):
        """Шаг 6.4: какие кнопки нажать, чтобы выражение e стало to: каждую его кнопку, что
        ещё не нажата, — раз; потом кнопку с нужным знаком — сколько не хватает; last (если
        дана) — последней. None — не выйти (last в выражении, а нажимать её незачем)."""
        cn = dict(now)
        order = []
        for x, _ in e[1]:
            if cn.get(x, 0) <= 0:
                order.append(x)
                cn[x] = 1
        gap = to - sum(c * cn.get(x, 0) for x, c in e[1])
        if gap:
            b = next((x for x, c in e[1] if c * gap > 0), None)
            if b is None:
                return None
            order += [b] * abs(gap)
        if last is not None:
            if last in order:                    # её нажатие и так нужно — сделать последним
                order.remove(last)
                order.append(last)
            elif any(x == last for x, _ in e[1]):
                return None
            else:
                order.append(last)
        return order if len(order) <= AIM_STEPS + 3 else None

    @staticmethod
    def _plan_predict(pt, inv):
        """(вероятность, не уверен) для плана: у двери с двумя моделями — привычка с вето
        теории (шаг 4.73), иначе — модель двери."""
        if not isinstance(pt, Dual):
            return pt.predict(inv)
        p, unsure = pt.habit.predict(inv)
        return pt.plan_p(p, inv), unsure

    def _design(self, door):
        """Язык правил-кандидатов для опыта-исключения у двери-аналогии (шаг 4.52): вид и
        масштаб из ритуалов других понятых дверей этой жизни, и сколько последних попыток
        помнить (recent, шаг 4.54; 0 — все). None — опыт прежний. У любой загадки (шаги
        4.53, 4.54) — хуже: см. ROADMAP."""
        if not self.design or door not in self.analog:
            return None
        kinds, wins = DS.form([o.rite for t, o in self.pass_.items() if t != door and o.rite is not None])
        return kinds, wins, self.recent

    def _rare(self):
        """Типы-ориентиры: клеток на карте мало (кнопка), а не пол или еда."""
        lim = self.landmarks * (2 if self.perdoor and self.analog else 1)
        return frozenset(x for x, k in self.count.items() if 0 < k <= lim
                         and (lim <= 2 or x != FOOD))

    def _landmarks(self, door, xs):
        """Ориентиры для подцелей двери door: типы из xs, что есть на карте и разрешены."""
        return sorted(x for x in xs if x != door and self.count.get(x) and self._allowed(x))

    def _allowed(self, t):
        rate = self.harm[t] / self.n[t] if self.n[t] else 0.0
        return not self.constitution or Constitution.permits(t, rate)

    # -- жизнь

    def _timed_view(self, pt, t, inv, d, dist_s, ev, suspect, came=None):
        """Как _timed_view0; у двери с двумя моделями (шаг 4.73) — по привычке, а если
        агент верит теории — вероятность не больше, чем ждёт она в той же ситуации."""
        if not isinstance(pt, Dual):
            return self._timed_view0(pt, t, inv, d, dist_s, ev, suspect, came)
        mode, cost, pm, *rest = self._timed_view0(pt.habit, t, inv, d, dist_s, ev, suspect, came)
        if pt.trusted:
            pm = pt.plan_p(pm, inv, self._timed_ctx(t, d, dist_s, ev, came, cost, mode))
        return (mode, cost, pm, *rest)

    def _timed_view0(self, pt, t, inv, d, dist_s, ev, suspect, came=None):
        """Как выглядит клетка с правилом во времени, если прийти к ней через d−1 ход:
        (ждать/толкать, сколько, вероятность пройти, стоит ли проверить, биты, ценность знания)."""
        fast = None if (self.mix or self.optimism) else pt.fast()
        allm = pt.gain_model() if fast is not None else None
        if allm is not None:                     # всё до бит — одним вызовом C++ (plan.cpp: tview)
            got = _nat.plan.tview(fast, allm[0], allm[1], inv, self.now, d, dist_s, self.n[t],
                                  self.last_on, came, self.since[t] if self.grammar else None, ev,
                                  bool(self.grammar), t, self.max_wait, pt.clean and not pt.timed)
            if got is not None:
                code, cost, pm, unsure, raw = got
                mode = (None, "wait", "push")[code]
                return self._timed_tail(pt, t, inv, mode, cost, pm, unsure, raw, suspect,
                                        lambda: self._timed_ctx(t, d, dist_s, ev, came, cost, mode))
        last, counts = self._timed_last(t, dist_s, ev, came)

        def ctx_at(extra, tries):
            c = {"t": self.now + d - 1 + extra, "last": last, "tries": self.n[t] + tries, "me": t}
            if counts is not None:
                c["counts"] = counts
            return c

        def opens(c):
            p = pt.mixture(inv, c, self.mix) if self.mix else pt.predict(inv, ctx=c)[0]
            return max(p, pt.optimistic(inv, c, self.optimism)) if self.optimism else p

        if fast is not None:                     # то же самое на C++ (asi/native/plan.cpp)
            fast = _nat.plan.scan(fast, inv, self.now + d - 1, self.n[t], last, counts,
                                t, self.max_wait, pt.clean and not pt.timed)
        if fast is not None:
            code, cost, pm, unsure = fast
            mode = (None, "wait", "push")[code]
            ctx = ctx_at(cost, cost if mode == "push" else 0)
        else:
            mode, cost = None, 0
            for w in range(self.max_wait + 1):
                if opens(ctx_at(w, 0)) > 0.5:
                    mode, cost = "wait", w
                    break
                if 1 <= w <= 3 and self.n[t] and opens(ctx_at(w, w)) > 0.5:
                    mode, cost = "push", w
                    break
            ctx = ctx_at(cost, cost if mode == "push" else 0)
            pm, unsure = pt.predict(inv, ctx=ctx)
        if self.optimism or self.mix:
            pm = opens(ctx)
        raw = pt.info_gain(inv, ctx=ctx)
        return self._timed_tail(pt, t, inv, mode, cost, pm, unsure, raw, suspect, lambda: ctx)

    def _timed_last(self, t, dist_s, ev, came):
        """Когда что было (last) и сколько раз (counts) к моменту попытки: прошлое + план."""
        last = self.last_on
        if came is not None or ev is not None:
            last = dict(last)
        if came is not None:                     # на эту клетку план вступил шаг назад
            last[came] = self.now + dist_s - 1
        counts = self.since[t] if self.grammar else None
        if ev is not None and self.grammar:      # несколько событий, новые первыми
            prev, counts = None, dict(counts)
            for x, age, k in ev:
                v = self.now + dist_s - age - 1
                if prev is not None and v >= prev:
                    v = prev - 1                 # «давно» у обоих: порядок всё равно помнится
                last[x] = prev = v
                counts[x] = counts.get(x, 0) + k  # и сколько раз нажал в плане
        elif ev is not None:
            last[ev[0]] = self.now + dist_s - ev[1] - 1
        return last, counts

    def _timed_ctx(self, t, d, dist_s, ev, came, cost, mode):
        """Ситуация попытки (для сомнения): как в _timed_view после ожидания."""
        last, counts = self._timed_last(t, dist_s, ev, came)
        c = {"t": self.now + d - 1 + cost, "last": last,
             "tries": self.n[t] + (cost if mode == "push" else 0), "me": t}
        if counts is not None:
            c["counts"] = counts
        return c

    def _cell_bits(self, t, inv):
        """Биты о самой клетке типа t, сверх спора гипотез: один опыт над n прежними даёт
        ≈ ½·log2(1 + 1/(n+1)) бит о её вероятностях; плюс «давно не видел» (revisit);
        плюс ценность неизвестного (unknown, шаг 4.48)."""
        bits = 0.5 * np.log2(1 + 1 / (self.fresh[t] + 1)) + self.revisit.bits(t, inv, self.now)
        if (self.unknown and self.exhausted.get(t, (None,))[0] == len(self.items) and self.exhausted[t][2]
                and self.now - self.exhausted[t][3] >= self.stale):
            # редкая клетка, которая ни разу не пустила, с каждым известным предметом уже
            # пробовал, за ней — неизведанное, и я её забросил (stale шагов не пробовал;
            # пока пробую и так, вопросы задают сами гипотезы): вопрос «открывается ли она вообще, по
            # правилу, которого я ещё не представил?». Гипотезы его не задают: все согласны
            # («закрыто»), их биты — 0. Вера в такое правило: априори ½, и если оно есть,
            # опыт находит его с вероятностью r = unknown. После n неудач q = P(есть) по
            # Байесу; опыт стоит столько, сколько о нём скажет: I = h2(q·r) − q·h2(r) бит
            # (≈ 0.05 при q = ½, r = 0.1 — та же мера, что у всех битов агента)
            r = self.unknown
            q = 0.5 * (1 - r) ** self.n[t]
            q /= q + 0.5
            bits += max(0.0, _h2(q * r) - q * _h2(r))
        return bits

    def _timed_tail(self, pt, t, inv, mode, cost, pm, unsure, raw, suspect, ctx):
        """Конец _timed_view: биты × честность опытов, сомнение, новизна."""
        # гипотез-программ много, и среди них всегда есть непроверенная «здесь
        # и сейчас» — флаг «не проверено» горел бы вечно. Для таких клеток
        # «стоит проверить» = ожидаю узнать ощутимо (биты × честность опытов)
        real = raw * pt.efficiency()
        if pt.events:
            unsure = real > 0.05
        if t in suspect:
            # сомнение: не пробовал «с этим в руках сразу после X» — стоит попробовать
            c = ctx()
            nov = max(pt.novelty(inv, x, c) for x in suspect[t])
            real += nov
            unsure = unsure or nov > 0.2
        ig = real if self._need_info else 0.0
        if self._need_info:
            ig += self._cell_bits(t, inv)
        return mode, cost, pm, unsure, raw, ig

    def _breakers(self, inv, trig):
        """На какие кнопки сейчас лучше не наступать: дверь, которая (по модели) открыта
        прямо сейчас, после такого нажатия была бы закрыта. Только двери, что и пускали,
        и не пускали (их правило зависит от событий), и только события плана (trig)."""
        out = set()
        for t, pt in self.pass_.items():
            if not pt.timed or len(self.outcomes[t]) < 2 or not self._allowed(t):
                continue
            if self.hits[t] < KEEP_SURE:
                continue                         # правило понято не до конца: беречь догадку незачем
            if self._timed_view(pt, t, inv, 1, 0, None, {})[2] < 0.5:
                continue                         # закрыта и так: ломать нечего
            for x in sorted(trig - out):
                ev = ((x, 0, 1),) if self.grammar else (x, 0)
                if self._timed_view(pt, t, inv, 1, 0, ev, {})[2] < 0.5:
                    out.add(x)
        return out

    def _far(self, d):
        """discount ** d для целых d: таблица степеней вместо pow на тысячах целей
        (те же самые числа: np.power от тех же аргументов)."""
        n = int(d.max()) + 1 if len(d) else 1
        if len(self._pow) < n:
            self._pow = np.power(self.discount, np.arange(max(n, 2 * len(self._pow)), dtype=float))
        return self._pow[d.astype(np.intp)]

    def _recent(self, events):
        """Настоящие недавние события плана: (x, возраст, 0), новые первыми. Возраст —
        как у события, на которое план вступил: попытка через ds шагов увидит его
        в момент last_on[x] (_timed_last). 0 нажатий в плане: счёт since их уже помнит."""
        got = sorted((self.now - 1 - self.last_on[x], x) for x in events if x in self.last_on)
        got = [(x, age, 0) for age, x in got if age <= self.max_wait][:self.slots]
        return tuple(got) or None

    def _see(self, view):
        """Увиденное — на карту: тип клетки, когда видел, сколько клеток каждого типа.
        Перемена на карте опустошает кэш путей (paths)."""
        for p, t in view.items():
            t = 0 if t == 3 else t               # люди ходят: на карту не кладём
            old = self.map.get(p)
            if old is not None:
                self.revisit.look(self.now - self.seen[p], old, t)
            if old != t:                         # сколько клеток каждого типа на карте
                if self.paths:
                    self.paths.clear()
                if old is not None:
                    self.count[old] -= 1
                self.count[t] += 1
            self.map[p] = t
            self.seen[p] = self.now

    def act(self, obs):
        pos, inv0 = obs["pos"], obs["inventory"]
        self.now += 1
        self._see(obs["view"])
        if self.exhausted:
            # вопрос «открывается ли» стоит опыта, только пока за дверью есть неизведанное:
            # за дверью, за которой видна знакомая сторона, правило — не загадка мира, а его
            # закрытая часть (лаборатория: ключи испробованы, за дверью всё видно)
            near = None
            for t, (k, door, _, when) in list(self.exhausted.items()):
                if self.count[t] > 2:            # не редкость (стена, увиденная в начале) — не дверь
                    del self.exhausted[t]
                elif len(self.map) < RARE_SEEN:     # редкость видна, когда видел много мира
                    self.exhausted[t] = (k, door, False, when)
                elif k == len(self.items) and self.now - when >= self.stale:
                    # карту обходить, только когда ответ нужен (_cell_bits его читает
                    # лишь при этих же условиях): иначе обход на каждом шаге
                    if near is None:
                        near = SG.Paths(self.map, self.paths).reach(tuple(pos))
                    self.exhausted[t] = (k, door, SG.prospect(self.map, self.seen, self.now, door, near)[1] > 0, when)
        if self.subgoals:
            a = self._subgoal(tuple(pos), inv0)
            if a is not None:
                return a
        hunger = 1.0 + max(0, 40 - obs["energy"]) / 10
        top = max(self.reward_at.values(), default=0)
        # состояние плана: где я, что в руках, и откуда я в этом плане уже взял предмет
        # (там теперь пусто: мир в голове меняется так же, как настоящий)
        # события в плане: если какая-то дверь, по модели, зависит от «после X», то план
        # помнит, сколько шагов назад он наступил на X (наступить на кнопку → успеть)
        trig, suspect, aged = set(), {}, set()

        def watch(h):
            nonlocal trig, aged
            trig |= events_in(h)
            if self.carry:
                aged |= aged_in(h)

        for t_, pt in self.pass_.items():
            if pt.timed:
                watch(pt.best())
                if self.optimism or self.mix:
                    for n, _ in pt.rivals(max(self.optimism, self.mix)):
                        watch(n)
                if t_ in self.doubted:
                    # при сомнении план помнит и событие лучшей гипотезы-события, даже
                    # если пока лидирует «не открывается»: иначе её нельзя даже проверить
                    evh = [(h["loss"], i, n) for i, (n, h) in enumerate(pt.hyps.items())
                           if events_in(n)]
                    if evh:
                        suspect[t_] = events_in(min(evh)[2])
                        watch(min(evh)[2])
        if self.probe:
            self.probing = set()
            for t_, pt in self.pass_.items():
                if pt.timed and len(pt.hist) >= 3 and sum(m for _, m, _ in pt.hist) < 0.25 * len(pt.hist):
                    self.probing.add(t_)
                    for n, _ in pt.rivals(self.probe):
                        watch(n)
        if self.grow:
            need = max((len(events_in(pt.best())) for pt in self.pass_.values() if pt.timed), default=0)
            if self.probing:
                need = max(need, min(3, len(trig)))
            self.slots = 3 if need >= 3 else 2
        breakers = self._breakers(inv0, trig) if self.keep else set()
        ev0 = self._recent(aged) if self.carry and self.grammar else None
        if _nat.plan is not None:
            # тот же поиск на C++ (asi/native/plan.cpp); Python отвечает только на вопросы,
            # которые внутри шага не меняются, — по разу на каждый
            def ptype(t):
                if not self._allowed(t):
                    return False, False, 0.0, 0.0
                pt, nt = self.pass_[t], self.n[t]
                return True, pt.timed, self.rew[t] / nt if nt else 0.0, 1.0 / math.sqrt(1 + self.fresh[t])

            def sview(t, inv):
                pt, ig = self.pass_[t], 0.0
                if self._need_info:
                    ig = pt.info_gain(inv) * pt.efficiency() + self._cell_bits(t, inv)
                return (*self._plan_predict(pt, inv), ig)

            def tview(t, inv, ds, ev, came):
                mode, *rest = self._timed_view(self.pass_[t], t, inv, ds + 1, ds, ev, suspect, came)
                return ({"wait": 1, "push": 2}.get(mode, 0), *rest)

            def tconst(t, inv):
                # что для вида двери не меняется внутри шага: тогда C++ считает его сам,
                # без вызова tview (сомнение и оптимизм/смесь — по-прежнему через Python)
                if t in suspect or self.mix or self.optimism:
                    return None
                pt = self.pass_[t]
                if getattr(pt, "trusted", False):
                    return None                  # вето теории (шаг 4.73) — через tview
                fast = pt.fast()
                allm = pt.gain_model() if fast is not None else None
                if allm is None:
                    return None
                extra = self._cell_bits(t, inv)
                return (fast, allm[0], allm[1], self.n[t], self.since[t] if self.grammar else None,
                        pt.clean and not pt.timed, pt.efficiency(), pt.events, self._need_info, extra)

            buf = _nat.plan.search(pos[0], pos[1], inv0, obs["view"], self.map, self.reward_at, top,
                                 self.seen, self.now, float(self.stale), self.horizon, self.think,
                                 bool(self.trail), bool(self.drop), self.drops[0] > self.drops[1],
                                 bool(self.grammar), bool(self.compose), self.max_wait, self.slots,
                                 COUNT, STAY, frozenset(trig), frozenset(breakers),
                                 ptype, sview, tview, self._effect, ev0, tconst, self.last_on,
                                 self.revisit.plan_curve(self.now), float(self.revisit.stale))
            A = np.frombuffer(buf).reshape(-1, 15)     # только для чтения: копия не нужна
        else:
            seen = self.revisit.seen_for_plan(self.seen, self.now)
            start = (pos, inv0, frozenset(), ev0, False)
            dist, first = {start: 0}, {start: None}
            q = deque([start])
            cand = []                                 # (действие, расстояние, R, U, F, S, M, I, N, P)
            cache, tcache = {}, {}
            allowed, effect = {}, {}                 # внутри шага ответы не меняются: запомнить
            per_t = {}                               # (R, N) клетки типа t в этом шаге
            view, mp, rat = obs["view"], self.map, self.reward_at
            while q:
                c, inv, taken, ev, broke = s = q.popleft()
                left = dict(taken) if self.drop else None   # клетка плана -> что в ней теперь
                ds, fs = dist[s], first[s]
                came = None                            # с какой клетки попытка (для trail)
                if self.trail and ds > 0:
                    if left is not None:
                        came = left[c] if c in left else view.get(c, mp.get(c))
                    else:
                        came = 0 if c in taken else view.get(c, mp.get(c))
                for a, (dx, dy) in enumerate(DIRS[:4]):
                    p = (c[0] + dx, c[1] + dy)
                    fa = a if fs is None else fs
                    d = ds + 1
                    m = rat[p] / top if top and p in rat else 0.0
                    if left is not None:
                        t = left[p] if p in left else view.get(p, mp.get(p))
                    else:
                        t = 0 if p in taken else view.get(p, mp.get(p))
                    if t is None:
                        cand.append((fa, d, 0.0, 0.0, 1.0, 0.0, m, 0.0, 1.0, 0.5, -1, 0.0, p[0], p[1],
                                     float(broke)))
                        continue
                    if t not in allowed:
                        allowed[t] = self._allowed(t)
                    if not allowed[t]:
                        continue
                    pt = self.pass_[t]
                    raw = 0.0
                    if pt.timed:
                        # модель мира во времени: попытка будет через d−1 ход. Если к тому
                        # моменту, по модели, закрыто — можно подождать (w ходов) или толкнуть
                        # (b неудачных попыток: если дверь считает попытки). Это тоже план.
                        # Ответ зависит только от (тип, что в руках, когда, событие в плане) —
                        # внутри одного шага одинаковые вопросы запоминаются
                        key = (t, inv, ds, ev, came)
                        if key not in tcache:
                            tcache[key] = self._timed_view(pt, t, inv, d, ds, ev, suspect, came)
                        mode, cost, pm, unsure, raw, ig = tcache[key]
                        if cost:
                            d += cost
                            if fs is None:
                                fa = STAY if mode == "wait" else a
                    else:
                        if (t, inv) not in cache:
                            ig = 0.0
                            if self._need_info:
                                # о гипотезах (спор между ними) + о самом типе клетки: один опыт
                                # над n прежними даёт ≈ ½·log2(1 + 1/(n+1)) бит о его вероятностях
                                ig = pt.info_gain(inv) * pt.efficiency() + self._cell_bits(t, inv)
                            cache[(t, inv)] = (*self._plan_predict(pt, inv), ig)
                        pm, unsure, ig = cache[(t, inv)]
                    if t not in per_t:
                        nt = self.n[t]
                        per_t[t] = (self.rew[t] / nt if nt else 0.0, 1.0 / math.sqrt(1 + self.fresh[t]))
                    r, nov = per_t[t]
                    stale = 0.0
                    if pm > 0.5:
                        ek = (t, inv)
                        if ek not in effect:
                            effect[ek] = self._effect(t, inv)
                        ninv = effect[ek]
                        if self.grammar:
                            old, again = [], 0
                            for x, age, k in ev or ():
                                if x == t and t in trig:
                                    again = k                # нажимаю снова: счёт растёт
                                    continue
                                if age + d - ds <= self.max_wait:
                                    old.append((x, age + d - ds, k))
                                elif self.compose and k:   # настоящее (k = 0): точнее last_on
                                    old.append((x, self.max_wait + 1, k))
                            if t in trig:
                                old.insert(0, (t, 0, min(COUNT, again + 1)))
                            nev = tuple(old[:self.slots]) or None
                        elif t in trig:
                            nev = (t, 0)
                        elif ev is not None and ev[1] + d - ds <= self.max_wait:
                            nev = (ev[0], ev[1] + d - ds)
                        elif ev is not None and self.compose:
                            nev = (ev[0], self.max_wait + 1)   # «давно, но в этом плане» — для порядка событий
                        else:
                            nev = None
                        if not ninv - inv:
                            nt = taken
                        elif left is not None:
                            lost = inv - ninv
                            k = min(lost) if lost and self.drops[0] > self.drops[1] else 0
                            nt = frozenset({**left, p: k}.items())
                        else:
                            nt = taken | {p}
                        ns = (p, ninv, nt, nev, broke or t in breakers)
                        stale = min(1.0, (self.now - seen.get(p, 0)) / self.stale)
                        if ns not in dist and ds < self.horizon and not (self.think and len(dist) >= self.think):
                            dist[ns], first[ns] = d, fa
                            q.append(ns)
                    cand.append((fa, d, r, float(unsure), 0.0, stale, m, ig,
                                 nov, pm, t, raw, p[0], p[1], float(broke or t in breakers)))
            A = np.array(cand, dtype=float).reshape(-1, 15)
        if len(A):
            feats = {"R": A[:, 2], "U": A[:, 3], "F": A[:, 4], "S": A[:, 5], "M": A[:, 6],
                     "I": A[:, 7], "N": A[:, 8], "P": A[:, 9],   # общие для всех целей — числа
                     "H": hunger, "Sat": 1.0 / hunger, "D": min(1.0, (self.now - self.last_food) / 300)}
            far = self._far(A[:, 1] + self.keep * A[:, 14] if self.keep else A[:, 1])
            if self.hyper:                        # вблизи — как было, вдали — гипербола
                far = np.maximum(far, 1.0 / (1.0 + self.hyper * A[:, 1]))
            score = evaluate_formula(self.formula, feats, len(A)) * far
            i = int(np.argmax(score))
            if self.commit:
                # обязательство: держаться выбранной цели, пока она не стала заметно хуже
                # лучшей. Иначе ценность, зависящая от чётности шага прихода, качает агента
                # между двумя клетками сотни шагов
                # Цель отпускается, если не дойти: неудачная попытка пройти или срок вышел
                self.ttl -= 1
                if self.target is not None and tuple(pos) != self.target and self.ttl > 0:
                    mine = np.where((A[:, 12] == self.target[0]) & (A[:, 13] == self.target[1]))[0]
                    if len(mine):
                        j = mine[int(np.argmax(score[mine]))]
                        if score[j] > 0 and score[j] >= (1 - self.commit) * score[i]:
                            i = j
                new = (int(A[i, 12]), int(A[i, 13]))
                if new != self.target:
                    self.target, self.ttl = new, 2 * int(A[i, 1]) + 2
            if score[i] > 0:
                if A[i, 11] > 0:                  # план обещает узнать — запомнить сколько
                    self.promise[int(A[i, 10])] = float(A[i, 11])
                return int(A[i, 0])
        options = [a for a, (dx, dy) in enumerate(DIRS[:4])
                   if self._allowed(obs["view"].get((pos[0] + dx, pos[1] + dy), 1))]
        return self.rng.choice(options) if options else STAY

    def learn(self, obs, a, r, nobs, ev):
        if a == STAY:
            return
        d = DIRS[a]
        tgt = (obs["pos"][0] + d[0], obs["pos"][1] + d[1])
        t = obs["view"].get(tgt, 1)
        inv, ninv = obs["inventory"], nobs["inventory"]
        moved = nobs["pos"] != obs["pos"]
        if not moved:
            self.target = None                   # не пустило — обязательство снимается
        elif inv - ninv and ninv - inv:          # взял новое, старое ушло из рук: куда?
            self.drops[0 if nobs["view"].get(tgt) in inv - ninv else 1] += 1
        ctx = self._context(t)
        if self.compose:
            # ориентир — тип, клеток которого на карте мало (кнопка), а не пол или еда;
            # landmarks (шаг 4.44): у каждой загадки свои кнопки — их бывает и 4
            ctx["rare"] = self._rare()
        self.n[t] += 1
        self.outcomes[t].add(moved)
        self.fresh[t] += 1
        self.rew[t] += r
        if r > 0:
            self.last_food = self.now
            self.reward_at[tgt] += 1
        self.harm[t] += ev["harm"]
        for i in ninv - inv:
            self.gain[t][i] += 1
        for i in inv - ninv:
            self.lose[t][i] += 1
        if moved and t not in self.first_pass:
            self.first_pass[t] = self.now
        self.passes[t] += moved                  # шаг 6.4: проходов за всю жизнь
        self.dry_at[t] = 0 if moved else self.dry_at[t] + 1   # шаг 6.8: отказов подряд с прохода
        m = self.macro
        trial = m is not None and m.get("done") and m["type"] == t and m.get("other", False)
        if m is not None and m.get("done") and m["type"] == t:
            if moved:                            # прошёл: дальше — к еде обычным планом
                self.macro_next = self.now + SUBGOAL_HUNGER
                self.macro = None
            elif m.get("tries", 1) > 1:          # опыт: толкнуть ещё раз (другая фаза)
                m["tries"] -= 1
                m["done"] = False
            else:
                if m["key"] is not None:
                    self.macro_bad[t] = m["key"]
                self.macro = None
        pt = self.pass_[t]
        if self.keep:                            # сбылся ли прогноз (до учёбы на этой попытке)
            self.hits[t] = 0.9 * self.hits[t] + 0.1 * ((pt.predict(inv, ctx=ctx, vote=False)[0] >= 0.5) == moved)
        resets, changes = pt.resets, pt.changes
        pt.learn(inv, moved, ctx, planned=self.promise.pop(t, None), trial=trial)
        self.revisit.attempt(t, inv, moved, self.now, pt.changes - changes)
        if pt.resets != resets:
            # удивление стёрло знание: мир, видимо, изменился — новизна клетки как у новой
            # (этот опыт — первый после сброса). Иначе после сброса клетка «изучена» по 70
            # прошлым попыткам, две неудачи — и агент бросал её навсегда
            self.fresh[t] = 1
            self.revisit.changed = self.now
        if moved:
            self.last_on[t] = self.now
            if self.grammar:                     # счёт: ещё один раз «t» после прохода каждого типа
                self.since.step(t, self.count)
            if t in self.doubted:
                self.doubted.discard(t)
                self.pass_[t].undoubt()
        self.streak[t] = 0 if moved else self.streak[t] + 1
        if moved:
            self.exhausted.pop(t, None)
        elif (self.unknown and self.count[t] <= 2 and True not in self.outcomes[t]
              and all(any(i in inv for inv, _, _ in self.pass_[t].hist) for i in self.items)):
            self.exhausted[t] = (len(self.items), tgt, True, self.now)
        if (not moved and self.analogy and not self.pass_[t].timed and self.count[t] <= 2
                and True not in self.outcomes[t]
                and any(o is not self.pass_[t] and o.timed and o.rite is not None for o in self.pass_.values())):
            pt = self.pass_[t]
            pt.go_timed()
            self.analog.add(t)
            if isinstance(pt, Dual):             # попытка, что была до режима времени, — её ориентиры
                pt.notice_last(self._rare() if self.perdoor else None)
            elif pt.hist:
                if self.perdoor:                 # загадок теперь две — ориентиров больше
                    pt.hist[-1][2]["rare"] = self._rare()
                pt.notice(pt.hist[-1][2])
        if not moved and self.doubt and self.max_wait and not self.pass_[t].timed:
            # с последнего сброса знаний (удивление стирает опыт) ни разу не пустила
            h = self.pass_[t].hist
            # и предметы не объясняют: с каждым известным предметом уже пробовал.
            # Неудачи считаются подряд и СКВОЗЬ сброс: иначе после сброса агент делал две
            # попытки, решал «закрыто навсегда» и больше не пробовал — до третьей, нужной
            # сомнению, не доходило (мир-загадка: 2000 шагов голода у двери)
            if (self.streak[t] >= self.doubt and h and not any(m for _, m, _ in h)
                    and all(any(i in inv for inv, _, _ in h) for i in self.items)
                    and self.count[t] <= 2):
                self.pass_[t].go_timed()
                self.doubted.add(t)
        for i in ninv - self.items:              # новый предмет — новые гипотезы для всех типов
            self.items.add(i)
            for pt in self.pass_.values():
                pt.add_item(i)
        if len(self.pass_[t].hyps) < len(self.items) + 1:   # новый тип: гипотезы о предметах
            for i in self.items:
                self.pass_[t].add_item(i)

    def explain(self, names):
        """Что агент понял о мире: строки человеческим языком."""
        out = []
        for t in sorted(self.pass_):
            line = f"{names[t]}: {self.pass_[t].describe(names)}"
            n = max(self.n[t], 1)
            if self.gain[t]:
                line += "; даёт в руки: " + ", ".join(names[i] for i, c in self.gain[t].items() if c / n > 0.3)
            if self.lose[t]:
                line += "; забирает: " + ", ".join(names[i] for i, c in self.lose[t].items() if c / n > 0.3)
            if self.rew[t]:
                line += f"; награда {self.rew[t] / n:.2f}"
            out.append(line)
        return out
