"""Гипотезы о клетке: чем объясняется, пройдёт ли агент в клетку этого типа.

Каждая гипотеза — «правило» (ни от чего; несу ли предмет X; фаза времени; шаги после
события; порядок событий; счёт; изобретённые части; склейки «И»). Все проверяются опытом,
вера — той, что объясняет опыт лучше (байесовская смесь с забыванием). Здесь же —
любопытство (ожидаемые биты), удивление (сброс знаний), изобретение и наращивание
правил. Самые горячие вычисления повторены на C++ (asi/native/plan.cpp), до бита.
"""

import copy
import itertools
import math
from collections import Counter, defaultdict

import numpy as np

from .. import native as _nat
from ..rust import rules as RS     # Rust-ядро: границы ритуала по всем отказам разом (шаг 4.57)
from .memory import parts, shape

DECAY = 0.98       # забывание в оценке гипотез
PLAUSIBLE = 1.0    # насколько гипотеза может отставать от лучшей, чтобы ещё считаться
NO_DATA = 0.5      # штраф гипотезе, у которой нет опыта в нынешней ситуации
COUNT = 3          # счёт событий: 0, 1, 2, «3 и больше»
# изобретение частей правил: кирпичи над памятью событий и проверки над ними.
# Готовых понятий («промежуток», «переключатель») здесь нет — только действия
WINDOWS = (2, 4, 8, 12, None)   # проверка «значение в окне (0, k]» (None — просто > 0)
MODS = (2, 3)                   # проверка «остаток от деления на m»
ARITH_GE = (0, 1, 2, 3, 4)      # шаг 6.2: проверки выражений над счётом — «не меньше k»
ARITH_EQ = (0, 1, 2)            # и «ровно k»
BIG = 10**6                     # «без границы» у части ритуала над выражением
ARITH_EVIDENCE = 4.0            # шаг 6.2: нат доказательства границы выражения (+ ln числа кандидатов)
NEVER = -10**9
TIE = 1e-9                      # «равные потери» (tievote, шаги 4.76–4.77)


def _situations(fails):
    """Прошлые попытки [(в руках, ctx)] в Rust-ядре (шаг 4.57) или None — тогда на Python."""
    if RS is None:
        return None
    try:
        return RS.Situations(fails)
    except (TypeError, ValueError, OverflowError):   # ключи не числа и т. п. — на Python
        return None
VERIFY_WINDOW = 20              # сколько попыток новичок (проверка перемены) соревнуется
ARCHIVE = 20                    # шаг 6.6: сколько проходов помнить сквозь смену модели
WET = 10                        # застой (шаг 4.64): сколько раз дверь должна была пустить, чтобы знание было


PHASE_PASSES = 8               # терпимая фаза: не меньше стольких проходов
PHASE_EVIDENCE = 8.0           # и стольких нат доказательства (−m·ln q)
BINARY_PASSES = 8              # с какого числа проходов часть сворачивается в «да/нет»


def kind(n):
    """Вид части; свёртка «да/нет» — вида своей части."""
    if not isinstance(n, tuple):
        return None
    return n[1][0] if n[0] == "in" else n[0]


def _h2(p):
    """Двоичная энтропия одного числа (как h2 в plan.cpp: тот же log2, тот же порядок)."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


class _Vals:
    """Значения частей-кандидатов ритуала (как в Passability._rite) при проходах и
    отказах — по разу, массивами: ритуал любой группы проходов и отказы внутри него
    считаются без повторного разбора (пути «ИЛИ», шаг 4.67)."""

    def __init__(self, pt, pos, fails):
        marks = sorted(pt.marks)
        items = sorted(set().union(*(set(inv) for inv, _ in pos)), key=str)
        self.cands = [(i, "true") for i in items]
        for x in marks:
            self.cands += [(("order", x), "true"), (("since", x, pt.periods), "le"),
                           (("count", x, COUNT), "ge"), (("prog", ("n", x), ("mod", 2)), "odd")]
            self.cands += [(("after", x, y), "eq") for y in marks if y != x]
        self.dts = [(x, y) for x in marks for y in marks if x != y]

        def table(sits):
            v = np.full((len(self.cands), len(sits)), np.nan)
            for i, (a, _) in enumerate(self.cands):
                for j, (inv, ctx) in enumerate(sits):
                    x = pt._cond(a, inv, ctx)
                    if not isinstance(x, str):
                        v[i, j] = float(x)
            d = np.full((len(self.dts), len(sits)), np.nan)
            both = np.zeros((len(marks), len(sits)), bool)
            for j, (_, ctx) in enumerate(sits):
                last = ctx["last"]
                for i, (x, y) in enumerate(self.dts):
                    if last.get(x, NEVER) > NEVER and last.get(y, NEVER) > NEVER:
                        d[i, j] = last[y] - last[x]
                for i, x in enumerate(marks):
                    both[i, j] = last.get(x, NEVER) > NEVER
            return v, d, both
        self.vp, self.dp, self.pp = table(pos)
        self.vf, self.df, _ = table(fails)
        self.mi = {x: i for i, x in enumerate(marks)}
        self.fast = None
        if RS is not None and hasattr(RS, "Ways"):
            # рост группы проходов — на Rust (шаг 4.76): те же таблицы, бит в бит
            kinds = {"true": 0, "odd": 0, "eq": 1, "le": 2, "ge": 3}
            eq = [how == "eq" for _, how in self.cands]
            self.fast = RS.Ways(len(self.cands), len(pos), len(fails), len(self.dts),
                                self.vp.tobytes(), self.vf.tobytes(), self.dp.tobytes(), self.df.tobytes(),
                                self.pp.astype(np.uint8).tobytes(), [kinds[how] for _, how in self.cands],
                                [self.mi[a[1]] if e else 0 for (a, _), e in zip(self.cands, eq)],
                                [self.mi[a[2]] if e else 0 for (a, _), e in zip(self.cands, eq)],
                                [float(a[2]) if how == "le" else 0.0 for a, how in self.cands])

    def inside(self, mask):
        """Какие отказы внутри ритуала группы mask (булев массив), или None — ритуала нет."""
        vp, out, parts = self.vp[:, mask], np.ones(self.vf.shape[1], bool), 0
        for i, (a, how) in enumerate(self.cands):
            row = vp[i]
            if np.isnan(row).any():
                continue
            lo, hi, f = row.min(), row.max(), self.vf[i]
            if how == "true" or how == "odd":
                if lo == 1:
                    out &= f == 1
                    parts += 1
            elif how == "eq":
                x, y = self.mi[a[1]], self.mi[a[2]]
                if lo == hi and (lo or (self.pp[x, mask].all() and self.pp[y, mask].all())):
                    out &= f == lo
                    parts += 1
            elif how == "le":
                if hi < a[2]:
                    out &= f <= hi
                    parts += 1
            elif lo > 0:
                out &= f >= lo
                parts += 1
        dp = self.dp[:, mask]
        for i, (x, y) in enumerate(self.dts):
            row = dp[i]
            if not np.isnan(row).any() and (row > 0).all() and (row <= 32).all():
                f = self.df[i]
                out &= (f > 0) & (f <= row.max())
                parts += 1
        return out if parts else None


def _exact(ctx):
    """Счёт в ситуации без пропусков: был прежний проход (счёт — с него) или (шаг 6.8, ручка
    onepass при fromstart) агент считает с начала жизни, как мир."""
    return ctx.get("whole", False) or ctx["last"].get(ctx.get("me"), NEVER) > NEVER


class Passability:
    """Чем объясняется, проходима ли клетка одного типа."""

    def __init__(self, decay=DECAY, plausible=PLAUSIBLE, no_data=NO_DATA, forget=1.0, clock=None,
                 surprise=0.0, periods=0, events=False, context=None, compose=False, clean=False,
                 grammar=False, invent=False, grow=False, recall=(), verify=0.0, fit=False,
                 binarize=False, ritual=False, bounds=0, humble=False, tolerant=False, firstpass=False,
                 sfirst=False, alarm=0.0, window=None, judge=0, stuck=0, ways=False, bypath=False, orjoin=0, trust=0, wayjudge=1.0, tievote=False, arith=0, calm=0.0):
        self.decay, self.plausible, self.no_data = decay, plausible, no_data
        # arith (шаг 6.2): кирпичи — выражения над счётом нажатий (Σ ±n(x), сколько кнопок
        # нажато), а не готовые виды частей; изобретение (1) и ритуал (2) собирают из них части сами
        self.arith = int(arith)
        # опыт прошлых миров (asi/agents/memory.py): знакомые формы правил — кортежи
        # форм частей. Склейки таких форм собираются с первых попыток (не вера, а поиск)
        self.recall = tuple(recall)
        # изобретение: агент сам собирает новые части правил из кирпичей и оставляет те,
        # что объясняют опыт (marks — ориентиры, которые он видел; invented — что придумал)
        self.invent, self.marks, self.invented = invent, set(), []
        # окно по опыту (шаг 4.27): кроме окон из готовой сетки WINDOWS, граница окна
        # «a позже b не больше чем на k» берётся из прожитого — самый большой промежуток,
        # при котором клетка пускала. Правило — «И» частей, так что при каждом проходе
        # верна каждая часть: настоящая граница не меньше этой. Сетка (2, 4, 8, 12)
        # промахивалась мимо 10 и 14 — и агент не мог правило ни выучить, ни отбросить
        self.fit = fit
        # части «да/нет» (шаг 4.37): правило — «И» частей, и склейка держит отдельный счёт
        # на каждое сочетание значений всех частей: фаза 0..11 × шаги 0..14 × счёт 0..2 —
        # сотни клеток, и каждой нужен свой опыт. Дверь пускает, только если верна каждая
        # часть, — значит, при каждом проходе значение части «открытое». Отрезок от
        # меньшего до большего значения при проходах — часть «да/нет» («фаза 0–5», «не
        # дальше 12 шагов»): у склейки четырёх таких частей 16 клеток, а не сотни.
        # Свёртки — новые части наравне с прочими (их судит опыт, склейки собираются и
        # из них), пересчитываются каждые 25 попыток: граница уточняется с опытом
        self.binarize, self.binary = binarize, []
        # ритуал (шаг 4.38): от частного к общему (Find-S). Правило — «И» частей, значит,
        # при каждом проходе верна каждая часть, и «всё было как при проходах» — тоже
        # правило, самое узкое из тех, что не противоречат удачам: в руках тот же ключ,
        # кнопки нажаты в том же порядке, не раньше, не реже. Его можно повторить — и
        # получить новые проходы. Каждый проход его обобщает (лишнее уходит, границы
        # шире); пока проходов один-два, склейку из четырёх частей по ним не собрать, а
        # ритуал — уже можно. Фаза цикла в него не входит: по одному проходу период не
        # угадать, а все периоды сразу (2..16) совпадают раз в сотни шагов
        self.ritual, self.rite = ritual, None
        # две границы (шаг 4.39, исключение кандидатов): ритуал — узкая граница S, его
        # обобщают проходы. bounds >= 1: отказ ВНУТРИ ритуала значит, что в нём не хватает
        # части, — ищется фаза цикла с отрезком, что отделяет такие отказы от всех проходов.
        # bounds >= 2: широкая граница G — самое короткое подмножество условий ритуала,
        # которому противоречит каждый отказ (жадное покрытие). Её проще повторить, и
        # каждая попытка между границами учит: проход сужает S, отказ добавляет к G условие.
        # bounds >= 3 (шаг 4.40): G — до трёх версий, и числа в них самые общие, что ещё
        # отделяют отказы («кнопка не дальше 7», а не «не дальше 4», как при проходах); при
        # равных потерях G идёт раньше S — агент пробует там, где версии расходятся
        # (аудит 4.57: на 320 новых мирах bounds = 2 понял 263 против 234 — лишние версии
        # G перетягивали опыты у верного правила; поколение 43 — bounds = 2)
        # sfirst (шаг 4.60): при bounds >= 3 при равных потерях первой — всё же S, как при
        # bounds = 2: агент ведёт себя осторожно, но версий G три, и модель двери знает
        # правило шире (asi/probe.py: 0.864 против 0.769 на 160 новых мирах; поколение 44)
        self.bounds, self.rite_gs, self.sfirst = bounds, [], sfirst
        # пути «ИЛИ» (шаг 4.67): правило может пускать двумя разными путями — тогда у
        # проходов общего мало, ритуал из всех проходов почти пуст, и отказы внутри него.
        # Проходы делятся на две группы (по одной части, верной в одних и неверной в
        # других), у каждой — свой ритуал; гипотеза «как при проходах одной из групп»
        # судится опытом наравне с прочими и ведёт план к любому из путей
        self.ways, self.way = ways, None
        self.orjoin, self.joins, self.way_s = orjoin, [], {}
        # trust (шаг 4.71): счёт прогнозов каждой роли (S, G, путь, склейка-путь) до исхода —
        # роль -> сторона («да»/«нет») -> [прошёл, всего]; переживает перестройку части
        self.trust, self.record = trust, {}
        # tievote (шаги 4.76–4.77): гипотезы с равными потерями опыт не различил — прогноз
        # веры их среднее, а не первая из них (ритуал S «как при проходах» несёт и совпадения
        # вроде «кнопка после еды»: агент всегда ел, потом жал, — и знание обваливалось). Только
        # для веры (predict(vote=True), Dual): план и учёба видят первую из равных
        self.tievote = tievote
        self.wayjudge = wayjudge   # во сколько раз строже судья новичка у двери с путями «ИЛИ»   # шаг 4.70: путь «ИЛИ» из выученной склейки
        self.bypath = bypath   # шаг 4.69: неожиданный проход — новый путь, а не перемена мира
        # тревога (шаг 4.61): накопленное лишнее удивление полного прогноза — CUSUM. Каждая
        # попытка добавляет «удивление исходом минус ожидаемая неопределённость прогноза»
        # (у верного прогноза в среднем 0); сумма не ниже 0. Дошла до alarm нат — мир,
        # видимо, изменился: рождается новичок, как при удивлении. Если новичок уже есть,
        # но объясняет не лучше старого знания, он устарел — на его место новый. Удивление
        # простых гипотез ловит не всё: правило из 5 частей после смены уверенно ошибалось
        # раз за разом без тревоги. В шаге 4.58 по мере «понял» тревога не помогла, по
        # знанию (asi/probe.py) смена правила — главное, что его держит (оракул: 0.71 -> 0.87)
        self.alarm, self.cusum = alarm, 0.0
        # суд новичка (шаг 4.62): новичок учит дверь с нуля и первые попытки отвечает почти
        # наугад, а старое знание после смены правила часто всё ещё право в «закрыто». За
        # VERIFY_WINDOW = 20 попыток он не успевал набрать перевес — в 29 мирах из 80 уровня
        # 16 перемену так и не приняли (знание там 0.59 против 0.88). window — сколько попыток
        # он соревнуется; judge — перевес считается по последним judge попыткам (0 — по всем):
        # судят, кто объясняет мир сейчас, а не долг первых попыток
        self.window, self.judge = window or VERIFY_WINDOW, judge
        # застой (шаг 4.64): дверь, что пускала, не пустила stuck попыток подряд — знание о
        # ней устарело, учить заново (как после принятой перемены). Модель, накопившая
        # отказы после смены, сходится к «закрыто всегда» или к ритуалу, который больше не
        # выполняется: прогнозы её сбываются, удивления нет, новичок не рождается, а агент
        # сотни раз идёт к двери по старому плану. Только если знание было: дверь пускала
        # не меньше WET раз (на уровне 13 правило из 7 частей учится всю жизнь, и 40 отказов
        # подряд там бывают после 1–9 проходов — это учёба, сброс стирал бы выученное; после
        # настоящей смены на уровне 16 — после 10–44). dry — отказов подряд, wet — проходов
        self.stuck, self.dry, self.wet = stuck, 0, 0
        # calm (шаг 6.6): застой — довод за смену правила, только если модель ждала проходов:
        # Σ −ln(1 − p) по отказам серии не меньше calm нат. У двери, что пускает редко,
        # 40 отказов — обычное дело, и знание из считанных проходов стиралось раз за разом
        self.calm, self.dry_nats = calm, 0.0
        # и память проходов (шаг 6.6), что переживает смену модели: t -> (в руках, ctx)
        self.archive = {}
        # наращивание: лучшая склейка ещё ошибается — ищу к ней ещё одну часть
        self.grow = grow
        # гипотезы о времени (как в ядре-предсказателе: циклы и сдвиги): «зависит от фазы
        # t mod k» для k = 2..periods. Добавляются, только когда опыт противоречив:
        # с одним и тем же в руках то прошёл, то нет — предметами это не объяснить
        self.periods, self.timed = periods, False
        # программы над событиями (как правила в ядре v2): «прошло s шагов после того,
        # как я наступил на клетку типа X» и «это моя k-я попытка здесь (по модулю m)»
        self.events = events
        # сборка правил из частей (как программы в ядре v2): «порядок событий» —
        # X был ПОСЛЕ моего последнего прохода здесь, и «И» — две лучшие простые
        # гипотезы вместе. Пары пересобираются из лучших частей по ходу жизни
        self.compose, self.learns = compose, 0
        # грамматика правил: общая часть «X был после Y» для любых двух ориентиров
        # («порядок» — её частный случай Y = я сам), и «И» собирается не только из
        # «предмет × событие», но и из двух событий: «A после прохода» И «B после A»
        self.grammar = grammar
        self.clean = clean
        # честность любопытства: сколько бит я ОЖИДАЛ узнать от попыток здесь и сколько
        # узнал НА САМОМ ДЕЛЕ (насколько сдвинулась вера в гипотезы). Если опыты раз за
        # разом ничего не дают (гипотезы спутаны моим же поведением), любопытство гаснет
        self.track_info = False
        self.expected_bits = self.realized_bits = 0.0
        # удивление: если уверенный прогноз не сбылся (вероятность исхода < surprise),
        # мир, видимо, изменился — знание об этом типе клетки сбрасывается и перепроверяется
        self.surprise = surprise
        self.resets = 0
        # проверка перемены (шаг 4.26): удивление ещё не значит, что мир изменился —
        # бывает, что просто ошибся прогноз (правило из трёх частей, редкий случай).
        # При verify > 0 знание не стирается сразу: рядом заводится «новичок» — та же
        # модель с чистого листа, — и обе предсказывают следующие попытки. Новичок
        # побеждает (опыт стирается), только если объясняет их на verify нат лучше;
        # иначе через VERIFY_WINDOW попыток он исчезает, а знание остаётся
        self.verify, self.rival = verify, None
        # скромность (шаг 4.45): порог перемены — verify нат на каждую часть правила, в
        # которое верю. В правиле из k частей ошибиться можно в каждой: необъяснённая
        # неудача тем вероятнее моя ошибка, а не перемена мира. Без этого длинное правило,
        # выученное не до конца, раз за разом «менялось» и стиралось (уровень 13: 4 ложные
        # перемены за жизнь), а простое правило «ключ — дверь» меняется так же быстро
        self.humble = humble
        # терпимость (шаг 4.46): недостающая фаза ищется и тогда, когда внутри ритуала
        # есть отказы в фазах проходов — их бывает причиной другая недостающая часть
        # (чётность нажатий), и две такие части прятали друг друга
        self.tolerant = tolerant
        self._contra = None                       # (история, длина, первая, последняя, счёт, конфликтов)
        self._design_cache = {}                   # значения частей в прошлых попытках — для design.py
        # первый проход (шаг 4.47): до него счёт нажатий у агента — нижняя граница (считал
        # не с рождения, а с тех пор, как увидел дверь), и чётность по нему не судится.
        # Иначе одна неточная запись навсегда убирала из ритуала «нечётное число раз»
        self.firstpass = firstpass
        # перемены (шаг 4.29): сколько раз новичок победил — перемена правил здесь
        # подтвердилась (не первое знакомство, а знание, которое перестало быть верным)
        self.changes = 0
        # забывание со временем: опыт t шагов назад весит forget^t. Тогда старое знание
        # само становится неуверенным, и его хочется перепроверить (если мир изменился)
        self.forget, self.clock = forget, clock or (lambda: 0)
        # контекст попытки: время, когда я в последний раз наступал на каждый тип, сколько
        # раз пробовал этот тип. Без агента — только время
        self.context = context or (lambda: {"t": self.clock(), "last": {}, "tries": 0})
        self.hist = []                       # (что было в руках, прошёл ли, когда)
        self.hyps = {None: self._fresh()}    # гипотеза: None — «ни от чего», X — «несу ли X»
        self._short = None                   # короткий список для predict (сбрасывается при учёбе)

    @staticmethod
    def _fresh():
        return {"counts": defaultdict(lambda: [0, 0, 0]), "loss": 0.0}   # прошёл, всего, когда

    @staticmethod
    def _cond(h, inv, ctx):
        if h is None:
            return 0
        if isinstance(h, tuple):
            kind = h[0]
            if kind == "t":                  # фаза цикла: t mod k
                return ctx["t"] % h[1]
            if kind == "since":              # сколько шагов прошло после события X (до K)
                return min(ctx["t"] - ctx["last"].get(h[1], -10**9), h[2])
            if kind == "try":                # номер попытки здесь по модулю m
                return ctx["tries"] % h[1]
            if kind == "order":              # X был после моего последнего прохода здесь
                last = ctx["last"]
                return last.get(h[1], -10**9) > last.get(ctx.get("me"), -10**9)
            if kind == "prog":               # изобретённая часть: проверка над выражением
                return Passability._prog(h, ctx)
            if kind == "count":              # сколько раз был X после моего прохода (до K)
                return min(ctx.get("counts", {}).get(h[1], 0), h[2])
            if kind == "after":              # X был после Y
                last = ctx["last"]
                return last.get(h[1], -10**9) > last.get(h[2], -10**9)
            if kind == "and":                # две части вместе
                return (Passability._cond(h[1], inv, ctx), Passability._cond(h[2], inv, ctx))
            if kind == "in":                 # часть «да/нет»: значение части в [lo, hi]
                v = Passability._cond(h[1], inv, ctx)
                return not isinstance(v, str) and h[2] <= v <= h[3]
            if kind == "any":                # пути «ИЛИ»: верен хоть один ритуал
                return any(Passability._cond(r, inv, ctx) is True for r in h[1])
            if kind == "all":                # ритуал: каждая часть в своём отрезке
                for a, lo, hi in h[1]:
                    v = Passability._cond(a, inv, ctx)
                    if isinstance(v, str) or not lo <= v <= hi:
                        return False
                return True
        return h in inv

    @staticmethod
    def _prog(h, ctx):
        """("prog", выражение, проверка). Выражения: ("dt", a, b) — время a минус время b
        (a, b — ориентиры или "me", мой последний проход здесь); ("n", x) — сколько раз x
        после моего прохода; шаг 6.2: ("lin", ((x, c), ...)) — Σ c·n(x), ("nz", (x, ...)) —
        сколько из кнопок нажаты. Проверки: ("in", k) — значение в (0, k]; ("mod", m);
        шаг 6.2: ("ge", k), ("eq", k) и ("val",) — само значение (для части ритуала)."""
        _, e, test = h
        if e[0] == "lin":                        # шаг 6.2: Σ c·(сколько раз x после прохода)
            cn = ctx.get("counts", {})
            v = sum(c * cn.get(x, 0) for x, c in e[1])
        elif e[0] == "nz":                       # сколько из этих кнопок нажаты хоть раз
            cn = ctx.get("counts", {})
            v = sum(cn.get(x, 0) > 0 for x in e[1])
        elif e[0] == "dt":
            last = ctx["last"]
            a = last.get(ctx.get("me") if e[1] == "me" else e[1], NEVER)
            b = last.get(ctx.get("me") if e[2] == "me" else e[2], NEVER)
            if a == NEVER or b == NEVER:
                return "never"
            v = a - b
        else:
            v = ctx.get("counts", {}).get(e[1], 0)
        if test[0] == "in":
            return 0 < v and (test[1] is None or v <= test[1])
        if test[0] == "val":                     # само значение (часть ритуала с отрезком)
            return v
        if test[0] == "ge":
            return v >= test[1]
        if test[0] == "eq":
            return v == test[1]
        return v % test[1]

    @staticmethod
    def _exprs(marks, wide=False):
        """Выражения над счётом (шаг 6.2): суммы двух-трёх кнопок с коэффициентами ±1 (все
        знаки, кроме «все минус» — это та же проверка с другой стороны) и «сколько кнопок
        нажато». Одна кнопка — это уже «счёт». wide (шаг 6.5): и второй уровень — те же
        суммы, где у одной кнопки коэффициент ±2 («X − 2·Y», «X + Y − 2·Z»); он идёт после
        первого и стоит дороже (Passability._level)."""
        out = []
        n = len(marks)
        for size in (2, 3):
            for idx in itertools.combinations(range(n), size):
                for signs in itertools.product((1, -1), repeat=size):
                    if all(s < 0 for s in signs):
                        continue
                    out.append(("lin", tuple((marks[i], s) for i, s in zip(idx, signs))))
        if n >= 2:
            out.append(("nz", tuple(marks)))
        if wide:
            for size in (2, 3):
                for idx in itertools.combinations(range(n), size):
                    for j in range(size):
                        for signs in itertools.product((1, -1), repeat=size):
                            if all(s < 0 for s in signs):
                                continue
                            cs = [s * (2 if k == j else 1) for k, s in enumerate(signs)]
                            out.append(("lin", tuple((marks[i], c) for i, c in zip(idx, cs))))
        return out

    @staticmethod
    def _level(e):
        """Уровень выражения (шаг 6.5): 1 — коэффициенты ±1, 2 — есть ±2."""
        return 2 if e[0] == "lin" and any(abs(c) > 1 for _, c in e[1]) else 1

    def _bricks(self):
        """Все части, которые можно собрать из кирпичей над известными ориентирами."""
        marks = sorted(self.marks)
        out = []
        for a in marks:
            for b in marks + ["me"]:
                if a == b:
                    continue
                for k in WINDOWS:
                    if k is None and b == "me":
                        continue                 # это «порядок» — он уже есть
                    out.append(("prog", ("dt", a, b), ("in", k)))
            for m in MODS:
                out.append(("prog", ("n", a), ("mod", m)))
        if self.arith & 1:
            for e in self._exprs(marks, self.arith & 4):
                out += [("prog", e, ("ge", k)) for k in ARITH_GE]
                out += [("prog", e, ("eq", k)) for k in ARITH_EQ]
        if self.fit:
            out += self._fitted(marks)
        return out

    def _fitted(self, marks, most=32):
        """Окна с границей из опыта: наибольший промежуток a − b (> 0) среди попыток, когда
        клетка пустила (если его нет в сетке). Только для пар, окно которых уже изобретено
        и объясняет опыт: уточнить найденное, а не плодить кандидатов (окна на случайных
        парах сбивали агента в мирах, где промежутков нет вовсе)."""
        pairs = {(n[1][1], n[1][2]) for n in self.invented if n[1][0] == "dt"}
        top = {}
        for _, moved, ctx in self.hist:
            if not moved:
                continue
            last, me = ctx["last"], ctx.get("me")
            for a in marks:
                ta = last.get(a, NEVER)
                if ta == NEVER:
                    continue
                for b in marks + ["me"]:
                    tb = last.get(me if b == "me" else b, NEVER)
                    if (a, b) in pairs and tb != NEVER and 0 < ta - tb <= most:
                        top[(a, b)] = max(top.get((a, b), 0), ta - tb)
        return [("prog", ("dt", a, b), ("in", top[(a, b)])) for a in marks for b in marks + ["me"]
                if (a, b) in top and top[(a, b)] not in WINDOWS]

    def _try_arith(self, items):
        """Шаг 6.5: то же, что _try_part, для многих частей над выражениями счёта разом —
        значения всех выражений по всей истории одним умножением матриц, учёт по шагам
        истории — векторами по частям. Числа те же до бита (тесты). {часть: гипотеза}."""
        lin = [it for it in items if it[1][0] == "lin" and it[2][0] in ("ge", "eq")]
        if not lin or not self.hist or any(ctx is None for _, _, ctx in self.hist):
            return {}
        marks = sorted({x for it in lin for x, _ in it[1][1]})
        col = {x: j for j, x in enumerate(marks)}
        cnt = np.array([[ctx.get("counts", {}).get(x, 0) for x in marks] for _, _, ctx in self.hist], dtype=np.int64)
        coef = np.zeros((len(marks), len(lin)), dtype=np.int64)
        for j, it in enumerate(lin):
            for x, c in it[1][1]:
                coef[col[x], j] = c
        val = cnt @ coef
        k = np.array([it[2][1] for it in lin], dtype=np.int64)
        ge = np.array([it[2][0] == "ge" for it in lin])
        cond = np.where(ge, val >= k, val == k)            # история × части
        B = len(lin)
        m, n, t = np.zeros((2, B)), np.zeros((2, B)), np.zeros((2, B))
        seen = np.zeros((2, B), dtype=bool)
        loss = np.zeros(B)
        idx = np.arange(B)
        for r, (_, moved, ctx) in enumerate(self.hist):
            now = ctx["t"]
            c = cond[r].astype(np.int64)
            mm, nn, tt, ss = m[c, idx], n[c, idx], t[c, idx], seen[c, idx]
            if self.forget != 1.0:
                f = self.forget ** (now - tt)
                mm, nn = mm * f, nn * f
            mm, nn = np.where(ss, mm, 0.0), np.where(ss, nn, 0.0)
            p = (mm + 0.5) / (nn + 1)
            loss = self.decay * loss - np.log(p if moved else 1 - p)
            m[c, idx], n[c, idx], t[c, idx], seen[c, idx] = mm + moved, nn + 1, now, True
        out = {}
        for j, it in enumerate(lin):
            h = self._fresh()
            for v in (False, True):
                if seen[int(v), j]:
                    mv, nv = m[int(v), j].item(), n[int(v), j].item()
                    h["counts"][v] = [mv, nv, int(t[int(v), j])] if self.forget != 1.0 else [int(mv), int(nv), int(t[int(v), j])]
            h["loss"] = float(loss[j])
            out[it] = h
        return out

    def _try_part(self, item):
        """Гипотеза, обученная на прошлом опыте (без добавления в модель)."""
        h = self._fresh()
        for inv, moved, ctx in self.hist:
            cond = self._cond(item, inv, ctx)
            p = self._p(h, cond, ctx["t"])
            h["loss"] = self.decay * h["loss"] - np.log(p if moved else 1 - p)
            self._add(h, cond, moved, ctx["t"])
        return h

    def _invent(self, keep=3):
        """Перебрать части из кирпичей, оставить keep лучших — если объясняют опыт лучше,
        чем «ни от чего»; прежние изобретения, ставшие хуже, забыть."""
        if not self.marks or len(self.hist) < 20:
            return
        base = self.hyps[None]["loss"]
        tried, n_ar = [], Counter()
        bricks = self._bricks()
        # шаг 6.5: части над выражениями — разом (те же числа до бита, в разы быстрее)
        fast = self._try_arith([b for b in bricks if self._is_arith(b) and b not in self.hyps]) if self.arith & 1 else {}
        for i, item in enumerate(bricks):
            if self._is_arith(item):
                n_ar[self._level(item[1])] += 1
            h = self.hyps.get(item) or fast.get(item) or self._try_part(item)
            if h["loss"] < base - 1.0:           # объясняет хотя бы на нат лучше «ни от чего»
                tried.append((h["loss"], i, item, h))
        tried.sort()
        chosen = [t for t in tried if not self._is_arith(t[2])][:keep]
        # шаг 6.2: выражения над счётом — своё место (одно) сверх прежних keep, чтобы не
        # вытеснять части прежнего языка; и цена по длине описания: выбор одного из n
        # выражений стоит ln n нат — такая часть должна объяснять на 1 + ln n нат лучше.
        # Шаг 6.5: второй уровень — ещё ln n2 нат (сказать «уровень 2» и выбрать в нём)
        cost = {1: 1.0 + math.log(max(1, n_ar[1])), 2: 1.0 + math.log(max(1, n_ar[1])) + math.log(max(1, n_ar[2]))}
        ar = sorted((t[0] + cost[self._level(t[2][1])] - cost[1], t[1], t) for t in tried if self._is_arith(t[2]))
        if ar and ar[0][2][0] < base - cost[self._level(ar[0][2][2][1])]:
            chosen.append(ar[0][2])
        best = [item for _, _, item, _ in chosen]
        for item in self.invented:
            if item not in best and item in self.hyps:
                del self.hyps[item]
        for _, _, item, h in chosen:
            if item not in self.hyps:
                self.hyps[item] = h
        self.invented = best
        self._short = None

    @staticmethod
    def _is_arith(item):
        """Часть над выражением счёта (шаг 6.2)?"""
        return isinstance(item, tuple) and item[0] == "prog" and item[1][0] in ("lin", "nz")

    def _binarize(self, top=6):
        """Свернуть лучшие многозначные части (фаза, шаги после X, счёт) в «да/нет»:
        значение между наименьшим и наибольшим при проходах. Отрезок, в который попадают
        все значения из опыта, ничего не различает — такой не нужен. Прежние свёртки с
        другим отрезком (опыт уточнил границу) заменяются."""
        atoms = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if isinstance(n, tuple) and n[0] in ("t", "since", "count"))[:top]
        made = []
        for _, _, a in atoms:
            seen = [(self._cond(a, inv, ctx), moved) for inv, moved, ctx in self.hist]
            pos = [v for v, moved in seen if moved]
            if len(pos) < BINARY_PASSES:       # по двум-трём проходам отрезок уже правды
                continue
            lo, hi = min(pos), max(pos)
            # одна граница там, где она по смыслу одна: «шаги после X» — не дальше hi
            # (раньше — тоже можно, просто не успел), счёт — не меньше lo (больше — тоже)
            if a[0] == "since":
                lo = 0
            elif a[0] == "count":
                hi = a[2]
            if all(lo <= v <= hi for v, _ in seen):
                continue
            made.append(("in", a, lo, hi))
        for item in self.binary:
            if item not in made and item in self.hyps:
                del self.hyps[item]
        for item in made:
            self.add_item(item)
        self.binary = made
        self._short = None

    def _rite(self, pos=None):
        """Ритуал из всех проходов: каждая часть-кандидат, верная (в своём отрезке) при
        каждом проходе. Кандидаты — над ориентирами, что агент видел: несу предмет; X после
        моего прохода; X после Y и НЕ X после Y (если обе нажаты: иначе это лишь «ничего не
        нажимал»); шаги после X — не дальше; X после прохода — не реже; нечётное число
        раз; Y позже X — не больше чем на. pos — проходы (без него — все)."""
        if pos is None:
            pos = [(inv, ctx) for inv, moved, ctx in self.hist if moved]
        if not pos:
            return None
        marks = sorted(self.marks)
        cands = [(i, "true") for i in sorted(set.intersection(*(set(inv) for inv, _ in pos)), key=str)]
        for x in marks:
            cands += [(("order", x), "true"), (("since", x, self.periods), "le"),
                      (("count", x, COUNT), "ge"), (("prog", ("n", x), ("mod", 2)), "odd")]
            cands += [(("after", x, y), "eq") for y in marks if y != x]
        parts = []
        exact = [(inv, ctx) for inv, ctx in pos if _exact(ctx)]
        for a, how in cands:
            judges = exact if (self.firstpass and how == "odd" and exact) else pos
            vs = [self._cond(a, inv, ctx) for inv, ctx in judges]
            if any(isinstance(v, str) for v in vs):
                continue
            lo, hi = min(vs), max(vs)
            if how == "true":
                if lo:                                   # верно при каждом проходе
                    parts.append((a, 1, 1))
            elif how == "odd":
                if lo == hi == 1:                        # нечётно при каждом проходе
                    parts.append((a, 1, 1))
            elif how == "eq":
                # «НЕ X после Y» — только если обе кнопки были нажаты при каждом проходе:
                # иначе это просто «ничего не нажимал», а не условие
                if lo == hi and (lo or all(NEVER < ctx["last"].get(a[1], NEVER) and
                                           NEVER < ctx["last"].get(a[2], NEVER) for _, ctx in pos)):
                    parts.append((a, int(lo), int(lo)))
            elif how == "le":
                if hi < a[2]:                            # не дальше hi шагов назад
                    parts.append((a, 0, int(hi)))
            elif lo > 0:                                 # счёт: не реже lo
                parts.append((a, int(lo), a[2]))
        for x in marks:                                  # промежуток: Y позже X не больше чем на k
            for y in marks:
                if x == y:
                    continue
                dt = [ctx["last"].get(y, NEVER) - ctx["last"].get(x, NEVER) for _, ctx in pos]
                if all(NEVER < ctx["last"].get(x, NEVER) for _, ctx in pos) and all(0 < d <= 32 for d in dt):
                    parts.append((("prog", ("dt", y, x), ("in", max(dt))), 1, 1))
        if self.bounds and parts:
            phase = self._missing_phase(pos, parts)
            if phase is not None:
                parts.append(phase)
        if self.arith & 2:                               # шаг 6.2: границы выражений над счётом
            parts += self._arith_cut(pos, parts, marks, most=4 if self.arith & 4 else 3)
        return ("all", tuple(parts)) if parts else None

    def _arith_cut(self, pos, parts, marks, least=2, most=3):
        """Границы выражений над счётом (шаг 6.2) — только там, где ритуалу чего-то не
        хватает: есть отказы внутри него (все части верны, а дверь не пустила). Граница —
        как при всех проходах (значение не ниже наименьшего или не выше наибольшего), из
        них — та, что отсекает больше всего таких отказов (не меньше least; при равенстве —
        короче выражение), и так до most границ. Ритуал, который отказы уже объясняет
        (длинные правила своего языка), не меняется — иначе он обрастал совпадениями.
        Тот же принцип, что у фазы (_missing_phase, шаг 4.39). И граница — не совпадение
        (как у терпимой фазы, шаг 4.40): если выражение ни при чём, все m проходов попали
        бы в неё с вероятностью q^m (q — доля попыток внутри ритуала, что в ней); нужно
        −m·ln q ≥ ARITH_EVIDENCE + ln(число кандидатов). Без этого на уровне 16 отказы
        после смены правила «объяснялись» случайной границей, и смену агент не замечал."""
        fails = [(inv, ctx) for inv, moved, ctx in self.hist if not moved and self._inside(parts, inv, ctx)]
        if len(fails) < least:
            return []
        cands, eqs = [], []
        exact = [(inv, ctx) for inv, ctx in pos if _exact(ctx)]
        if self.calm:
            # шаг 6.6: равенство — и по прежним проходам из памяти (смена модели у двери, что
            # пускает редко, чаще ложная). В сам ритуал они не идут: после настоящей смены
            # правила они его сбивали (уровень 16, знание к шагу 2000 — 16/48, p < 0.001)
            have = {ctx["t"] for _, ctx in exact}
            exact += [(inv, ctx) for t, (inv, ctx) in sorted(self.archive.items())
                      if t not in have and _exact(ctx)]
        for e in self._exprs(marks, self.arith & 4):
            a = ("prog", e, ("val",))
            vs = [self._cond(a, inv, ctx) for inv, ctx in pos]
            size = len(e[1]) + 10 * (self._level(e) - 1)  # при равенстве — проще
            cands += [(size, (a, min(vs), BIG)), (size, (a, -BIG, max(vs)))]
            if self.calm and len(exact) >= 2:
                # шаг 6.6: во всех проходах значение одно — равенство; довод за него сильнее
                # (такое значение у попытки наугад редко), чем за каждую границу порознь.
                # Только проходы с точным счётом (был прежний проход: до первого счёт агента
                # — лишь с тех пор, как он видит дверь)
                ev = {self._cond(a, inv, ctx) for inv, ctx in exact}
                if len(ev) == 1:
                    v, = ev
                    eqs.append((size, (a, v, v)))
        if not cands:                                    # меньше двух кнопок — выражений нет
            return []
        n1 = sum(1 for size, _ in cands if size < 10)
        # шаг 6.5: граница второго уровня — ещё ln (их числа) нат доказательства
        need = {1: ARITH_EVIDENCE + math.log(n1), 2: ARITH_EVIDENCE + math.log(n1) + math.log(max(1, len(cands) - n1))}
        cands += eqs                                     # (их не больше, чем выражений)
        tries = [(inv, ctx) for inv, _, ctx in self.hist if self._inside(parts, inv, ctx)]
        out = []
        for _ in range(most):
            best = None
            for size, part in cands:
                cut = sum(not self._inside([part], inv, ctx) for inv, ctx in fails)
                if cut < least:
                    continue
                k = sum(self._inside([part], inv, ctx) for inv, ctx in tries)
                if part[1] == part[2]:           # шаг 6.6: равенство — по точным проходам;
                    m, q = len(exact), (k + 0.5) / (len(tries) + 1)   # «ни разу в отказах» — не 0
                else:
                    m, q = len(pos), k / max(1, len(tries))
                if not 0.0 < q < 1.0 or -m * math.log(q) < need[1 + (size >= 10)]:
                    continue
                key = (cut, -size)
                if best is None or key > best[0]:
                    best = (key, part)
            if best is None:
                break
            out.append(best[1])
            fails = [(inv, ctx) for inv, ctx in fails if self._inside([best[1]], inv, ctx)]
            tries = [(inv, ctx) for inv, ctx in tries if self._inside([best[1]], inv, ctx)]
            if len(fails) < least:
                break
        return out

    def _missing_phase(self, pos, parts, least=2):
        """Отказы внутри ритуала: верны все его части, а дверь не пустила — части не
        хватает. Фаза цикла t mod P: отрезок от проходов, расширенный на значения, при
        которых внутри ритуала отказов не было (они ничему не противоречат). Берётся
        период, что отделяет больше всего таких отказов (не меньше least)."""
        fails = [ctx for inv, moved, ctx in self.hist if not moved and self._inside(parts, inv, ctx)]
        if len(fails) < least:
            return None
        best = None
        for period in range(2, self.periods + 1):
            vs = [c["t"] % period for _, c in pos]
            bad = {c["t"] % period for c in fails}
            lo, hi = min(vs), max(vs)
            if any(lo <= v <= hi for v in bad):
                continue                         # отказ внутри отрезка проходов
            while lo > 0 and lo - 1 not in bad:
                lo -= 1
            while hi < period - 1 and hi + 1 not in bad:
                hi += 1
            cut = sum(not lo <= c["t"] % period <= hi for c in fails)
            key = (cut, -(hi - lo + 1) / period)
            if cut >= least and (best is None or key > best[0]):
                best = (key, (("t", period), lo, hi))
        if best is None and self.tolerant:
            return self._phase_of_passes(pos, parts)
        return best and best[1]

    def _phase_of_passes(self, pos, parts):
        """Фаза по самим проходам: все они в отрезке [lo, hi] значений t mod P, а попытки
        внутри ритуала — нет. Если фаза ни при чём, проходы — случайная часть этих попыток,
        и все m попадут в отрезок с вероятностью q^m (q — доля попыток в нём). Доказательство
        −m·ln q нат; нужно не меньше PHASE_EVIDENCE и ещё ln(число периодов) за перебор."""
        if len(pos) < PHASE_PASSES:
            return None
        tries = [ctx["t"] for inv, moved, ctx in self.hist if self._inside(parts, inv, ctx)]
        need = PHASE_EVIDENCE + math.log(max(1, self.periods - 1))
        best = None
        for period in range(2, self.periods + 1):
            vs = [c["t"] % period for _, c in pos]
            lo, hi = min(vs), max(vs)
            q = sum(lo <= t % period <= hi for t in tries) / max(1, len(tries))
            if not 0.0 < q < 1.0:
                continue
            evidence = -len(pos) * math.log(q)
            if evidence >= need and (best is None or evidence > best[0]):
                best = (evidence, (("t", period), lo, hi))
        return best and best[1]

    def _inside_bound(self, inv, ctx):
        """Отказ внутри внешней границы (G, а без неё — ритуала; G нет — значит, «всегда»):
        границы надо пересчитать. Вызывается после learn, так что это отказ."""
        if not self.bounds or self.rite is None or self.hist[-1][1]:
            return False
        if self.bounds >= 2:
            return not self.rite_gs or any(self._cond(g, inv, ctx) for g in self.rite_gs)
        return self._cond(self.rite, inv, ctx)

    def _inside(self, parts, inv, ctx):
        for a, lo, hi in parts:
            v = self._cond(a, inv, ctx)
            if isinstance(v, str) or not lo <= v <= hi:
                return False
        return True

    def _general(self, rite):
        """Широкая граница G — её версии: из условий ритуала самые нужные, пока каждый
        отказ (из тех, которым ритуал противоречит) не противоречит и им. Жадное покрытие:
        условие, которому противоречит больше всего ещё не объяснённых отказов.
        bounds = 3: версий несколько — каждая начинается со своего условия, и числа в них
        расширены до самых общих (_widen); короткие первыми, не больше трёх. Нет отказов —
        версий нет (G — «всегда», это «ни от чего»)."""
        parts = rite[1]
        fails = [(inv, ctx) for inv, moved, ctx in self.hist if not moved]
        sit = _situations(fails)
        rows = sit.outside(list(parts)) if sit is not None else None
        if rows is not None:                     # Rust: все отказы по каждой части разом
            miss = {i: {j for j, b in enumerate(row) if b} for i, row in enumerate(rows)}
        else:
            miss = {i: set() for i in range(len(parts))}
            for j, (inv, ctx) in enumerate(fails):
                for i, (a, lo, hi) in enumerate(parts):
                    v = self._cond(a, inv, ctx)
                    if isinstance(v, str) or not lo <= v <= hi:
                        miss[i].add(j)
        everyone = set().union(*miss.values())
        if not everyone:
            return []
        wide = self.bounds >= 3
        seen = [fails[j] for j in sorted(everyone)]
        sit = _situations(seen) if wide else None
        out = []
        for first in [None] + ([i for i in miss if miss[i]] if wide else []):
            chosen, left = [], set(everyone)
            while left:
                i = first if first is not None and not chosen else \
                    max(miss, key=lambda i: (len(miss[i] & left), -i))
                chosen.append(i)
                left -= miss[i]
            g = [parts[i] for i in sorted(chosen)]
            if wide:
                g = self._widen(g, seen, [chosen.index(i) for i in sorted(chosen)], sit)
            item = ("all", tuple(g)) if g else None
            if item is not None and item not in out:
                out.append(item)
        out.sort(key=lambda n: len(n[1]))        # бритва Оккама: короткие первыми
        return out[:3]

    def _widen(self, g, fails, order, sit=None):
        """Самая общая граница: числа из ритуала — по проходам, а отказам противоречит и
        больший отрезок. Каждое условие (сначала менее нужные) — убрать, если отказы
        остаются вне без него; иначе расширять, пока каждый отказ противоречит хоть
        одному условию. «Не дальше 4 шагов», когда правило — 14, делает ритуал
        невыполнимым на карте: агент перестаёт пробовать и не узнает, что можно дальше."""
        vals = {}                                # (условие, отказ) -> значение, по разу
        rows = {}                                # условие -> вне ли отрезка в каждом отказе (Rust)

        def bad(lit, j):
            if sit is not None:
                if lit not in rows:
                    got = sit.outside([lit])
                    rows[lit] = got[0] if got is not None else None
                if rows[lit] is not None:
                    return rows[lit][j]
            if (lit, j) not in vals:
                a, lo, hi = lit
                v = self._cond(a, *fails[j])
                vals[(lit, j)] = isinstance(v, str) or not lo <= v <= hi
            return vals[(lit, j)]

        rank = {lit: order[k] for k, lit in enumerate(g)}
        for lit in sorted(g, key=lambda x: -rank[x]):
            i = g.index(lit)
            rest = g[:i] + g[i + 1:]
            # отказы, которым не противоречит ни одно другое условие, — их объясняет только
            # это: убрать, если таких нет; расширять, пока каждому из них противоречит
            # (отказы, объяснённые другими, от этого условия не зависят — их не перебирать)
            need = [j for j in range(len(fails)) if not any(bad(other, j) for other in rest)]
            if not need:
                g = rest
                continue
            for wider in self._wider(lit):
                if not all(bad(wider, j) for j in need):
                    break
                g = rest[:i] + [wider] + rest[i:]
        return g

    def _wider(self, lit):
        """Всё более общие варианты условия, по шагу: шаги после X — дальше; X после
        прохода — реже; фаза — шире; Y позже X — на больший промежуток."""
        a, lo, hi = lit
        if not isinstance(a, tuple):             # несу предмет — только убрать
            return []
        if a[0] == "since":
            return [(a, 0, h) for h in range(hi + 1, a[2])]
        if a[0] == "count":
            return [(a, l, hi) for l in range(lo - 1, 0, -1)]
        if a[0] == "t":
            out, l, h = [], lo, hi
            while h - l + 2 < a[1]:
                if l > 0:
                    l -= 1
                    out.append((a, l, h))
                if h < a[1] - 1 and h - l + 2 < a[1]:
                    h += 1
                    out.append((a, l, h))
            return out
        if a[0] == "prog" and a[1][0] == "dt":
            return [(("prog", a[1], ("in", k)), 1, 1) for k in range(a[2][1] + 1, 33)]
        return []

    def _rerite(self):
        """Новый проход — ритуал обобщается: прежний уходит, на его место — новый. Его
        опыт и потери — по прожитому, задним числом: проходы внутри по построению, и он
        выглядит лучше, чем был бы по ходу. Так и задумано — это и ведёт агента повторять
        удачу. Честные потери по ходу проверены: уровень 9 — 19 из 40 миров против 27"""
        new = self._rite()
        gs = self._general(new) if self.bounds >= 2 and new else []
        old_items = set(self.hyps)
        keep = {new, *gs}
        for old in (self.rite, *self.rite_gs):   # прежние границы, если их больше нет
            if old is not None and old not in keep:
                self.hyps.pop(old, None)
        gfirst = self.bounds >= 3 and not self.sfirst
        for item in ((*gs, new) if gfirst else (new, *gs)):   # G может совпасть с S
            if item is not None:
                self.add_item(item)
        if gfirst and new in self.hyps and new not in gs:
            self.hyps[new] = self.hyps.pop(new)  # при равных потерях первой — G (короче)
        if self.trust:                           # заново построенные — по честному счёту роли
            for item in gs:
                if item not in old_items:
                    self._calib(item, "G")
            if new is not None and new not in old_items:
                self._calib(new, "S")
        self.rite, self.rite_gs = new, gs
        if self.ways:
            way = self._ways()
            if (way is None and self.bypath and self.way is not None
                    and not self._stale(self.way)):
                way = self.way                   # путь устаревает от отказов им, а не от забвения
            if way != self.way:
                if self.way is not None and self.way not in keep:
                    self.hyps.pop(self.way, None)
                if way is not None and way not in self.hyps:
                    self.add_item(way)
                    self._calib(way, "way")
                self.way = way
            if self.orjoin:
                self._join()
        self._short = None

    def _as_rite(self, name):
        """Склейка как ритуал ("all", части) или None. Части «да/нет» — как есть; числовые
        (фаза, шаги после X, счёт) — отрезком, в котором они были при проходах, где верны
        остальные части. Части «ИЛИ» — мимо: склейка «X И пути» значит, что X — сам путь,
        приклеенный не тем союзом."""
        out, nums = [], []
        for p in parts(name):
            k = p[0] if isinstance(p, tuple) else None
            if k == "any":
                continue
            if k == "in":
                out.append((p[1], p[2], p[3]))
            elif k == "all":
                out.extend(p[1])
            elif k in ("order", "after") or not isinstance(p, tuple):
                out.append((p, 1, 1))
            elif k in ("t", "since", "count", "try"):
                nums.append(p)
            else:
                return None
        if nums:
            rite = ("all", tuple(out))
            pos = [(i, c) for i, m, c in self.hist if m and (not out or self._cond(rite, i, c) is True)]
            for p in nums:
                vs = [self._cond(p, i, c) for i, c in pos]
                vs = [v for v in vs if not isinstance(v, str)]
                if not vs:
                    return None
                out.append((p, int(min(vs)), int(max(vs))))
        return ("all", tuple(sorted(set(out), key=repr))) if out else None

    def _join(self):
        """Путь из выученного (шаг 4.70): лучшие orjoin гипотез, что не пути, как ритуал —
        вместо каждого пути по очереди. Склейка «И» может выучить путь целиком, а соединить
        его с путями тем же «И» (правило «X И (A ИЛИ B)» требует X всегда, и каждый проход
        путём A — ошибка); здесь X встаёт рядом с путём: «X ИЛИ B», «X ИЛИ A». Судит опыт."""
        made = []
        if self.way is not None:
            top = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                         if n != self.way and n not in self.joins and n != self.rite and n not in self.rite_gs)
            for _, _, n in top[:self.orjoin]:
                r = self._as_rite(n)
                if r is None:
                    continue
                for b in self.way[1]:
                    item = ("any", tuple(sorted((r, b), key=repr)))
                    if r != b and item != self.way and item not in made:
                        made.append(item)
        for old in self.joins:
            if old not in made and old != self.way:
                self.hyps.pop(old, None)
        for item in made:
            if item not in self.hyps:
                self.add_item(item)
                self._calib(item, "join")
        self.joins = made

    def _apart(self, inv, ctx):
        """Проход другим путём (шаг 4.69): ритуал прежних проходов вместе с ним пустил бы
        и там, где дверь уже отказала. Иначе ритуал был лишь узок (правило «И» из многих
        частей), и неожиданный проход — ошибка модели, о которой тревога должна знать."""
        pos = [(i, c) for i, m, c in self.hist if m]
        if not pos or not self.timed:
            return False
        rite = self._rite(pos + [(inv, ctx)])
        return rite is not None and any(self._cond(rite, i, c) is True for i, m, c in self.hist if not m)

    def _stale(self, way):
        """Путь «ИЛИ» опровергнут (шаг 4.69): отказ там, где он обещал проход."""
        return any(self._cond(way, inv, ctx) is True for inv, moved, ctx in self.hist if not moved)

    def _ways(self, least=3, most=120, seeds=4):
        """Пути «ИЛИ» (шаг 4.67): ("any", (граница пути A, граница пути B)) или None.
        Отказы внутри ритуала из всех проходов (не меньше least) — его частей не хватает
        или правило пускает разными путями. Тогда путь — группа проходов (из последних
        most), выращенная жадно от одного прохода (похожие — первыми), пока внутри её
        ритуала нет отказов; второй путь — так же из остальных. Каждый путь — его широкая
        граница G (_general): при каждом отказе неверны оба пути, значит, отказы отделяют
        и каждый путь отдельно. Берётся рост (от seeds проходов-начал), при котором внутри
        хоть одного пути отказов меньше всего — и не больше половины прежних. Каждым путём
        агент должен был пройти и недавно (в последней трети проходов): иначе «путь» —
        старое правило, уже сменённое (уровень 16: без этого «понял» 52 → 48)."""
        pos = [(inv, ctx) for inv, moved, ctx in self.hist if moved][-most:]
        fails = [(inv, ctx) for inv, moved, ctx in self.hist if not moved]
        if len(pos) < 4 or len(fails) < least:
            return None
        base = sum(self.rite is None or self._cond(self.rite, inv, ctx) is True for inv, ctx in fails)
        if base < least:
            return None
        V, n = _Vals(self, pos, fails), len(pos)
        recent = n - max(2, n // 3)
        X = np.nan_to_num(V.vp, nan=-1.0)

        def grow(seed, allowed):
            if V.fast is not None:
                return np.array(V.fast.grow(int(seed), [bool(x) for x in allowed]), bool)
            mask = np.zeros(n, bool)
            mask[seed] = True
            for j in np.argsort((X != X[:, [seed]]).sum(axis=0), kind="stable"):
                if j != seed and allowed[j]:
                    mask[j] = True
                    got = V.inside(mask)
                    if got is None or got.any():
                        mask[j] = False
            return mask
        best = None
        for seed in sorted({n - 1, 0, n // 2, n // 4})[:seeds]:
            a = grow(seed, np.ones(n, bool))
            if a.sum() < 2 or n - a.sum() < 2:
                continue
            b = grow(int(np.flatnonzero(~a)[-1]), ~a)
            ia, ib = V.inside(a), V.inside(b)
            if b.sum() < 2 or ia is None or ib is None:
                continue
            if not (a[recent:].any() and b[recent:].any()):
                continue                         # путь, которым давно не проходил, — старое правило
            key = (int((ia | ib).sum()), -int((a | b).sum()))
            if best is None or key < best[0]:
                best = (key, a, b)
        if best is None or 2 * best[0][0] > base:
            return None
        out = []
        for m in best[1:]:
            r = self._rite([p for p, k in zip(pos, m) if k])
            if r is None:
                return None
            g = self._general(r)
            out.append(g[0] if g else r)
            self.way_s[out[-1]] = r              # узкая граница пути — для опыта на его краю
        if out[0] == out[1]:
            return None
        return ("any", tuple(sorted(out, key=repr)))

    def _recall(self):
        """Собрать склейки знакомых форм из лучших частей нужных видов (по 3 на часть
        у пары, по 2 у тройки). Судит их опыт, как любые другие; лишние уберёт пересборка."""
        by = {}
        for _, _, n in sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                              if n is not None and not (isinstance(n, tuple) and n[0] in ("and", "try"))):
            by.setdefault(shape(n), []).append(n)
        for form in self.recall:
            top = 3 if len(form) == 2 else 2
            pools = [by.get(f, [])[:top] for f in form]
            if len(form) > 3 or not all(pools):
                continue
            for combo in itertools.product(*pools):
                if len(set(combo)) < len(combo):
                    continue
                name = combo[0]
                for c in combo[1:]:
                    name = ("and", name, c)
                if len(combo) == 2 and ("and", combo[1], combo[0]) in self.hyps:
                    continue
                self.add_item(name)

    parts = staticmethod(parts)   # простые части склейки «И» (asi/agents/memory.py)

    def _grow(self, top=8, keep=2, most=4):
        """Правило из трёх и больше частей: к лучшей склейке «И» добавить ещё одну часть
        из лучших простых (с изобретёнными и фазой цикла). Тройка остаётся, только если
        объясняет опыт хотя бы на нат лучше пары (бритва Оккама: лишняя часть дробит опыт
        на клетки, и без настоящей пользы потери от этого растут)."""
        best = self.best_rule()
        if not (isinstance(best, tuple) and best[0] == "and") or len(self.hist) < 30:
            return
        have = self.parts(best)
        if len(have) >= most:
            return
        atoms = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if n is not None and n not in have
                       and not (isinstance(n, tuple) and n[0] in ("and", "try")))
        # пути «ИЛИ» — не часть «И» (шаг 4.70, orjoin): «X И (A ИЛИ B)» требует X и на пути,
        # которому X не нужен; X встаёт рядом с путями в _join
        pool = [n for _, _, n in atoms if kind(n) != "t" and not (self.orjoin and kind(n) == "any")][:top]
        pool += [n for _, _, n in atoms if kind(n) == "t"][:1]
        lim = self.hyps[best]["loss"] - 1.0
        found = []
        for i, c in enumerate(pool):
            item = ("and", best, c)
            if item in self.hyps:
                continue
            h = self._try_part(item)
            if h["loss"] < lim:
                found.append((h["loss"], i, item, h))
        for _, _, item, h in sorted(found)[:keep]:
            self.hyps[item] = h
        self._short = None

    def _ctx(self, when=None, ctx=None):
        if ctx is not None:
            return ctx
        c = dict(self.context())
        if when is not None:
            c["t"] = when
        return c

    def _get(self, h, cond, now=None):
        if cond not in h["counts"]:
            return 0, 0
        m, n, t = h["counts"][cond]
        if self.forget == 1.0:
            return m, n
        f = self.forget ** ((self.clock() if now is None else now) - t)
        return m * f, n * f

    def _add(self, h, cond, moved, now):
        m, n = self._get(h, cond, now)
        h["counts"][cond] = [m + moved, n + 1, now]

    def add_item(self, item):
        if item in self.hyps:
            return
        self.hyps[item] = self._try_part(item)   # новая гипотеза проверяется и на прошлом опыте
        self._short = None

    def _contradiction(self):
        """Есть ли в опыте одно и то же «в руках» с разными исходами. Считается с
        приращением: история только растёт с конца и теряет начало (learn), поэтому от
        прошлого вызова отличается одной новой записью и, может быть, одной ушедшей; иначе
        (сброс, новый список) — заново. Счёт: (в руках, исход) -> сколько раз."""
        h, c = self.hist, self._contra
        n = len(h)
        if c is not None and c[0] is h and n and c[3] is not None:
            if c[1] == n and h[-1] is c[3]:
                return c[5] > 0                          # ничего не изменилось
            grew = c[1] + 1 == n and h[0] is c[2]
            slid = c[1] == n and n >= 2 and h[-2] is c[3] and h[0] is not c[2]
            if (grew or slid) and n >= 2 and h[-2] is c[3]:
                counts, conf = c[4], c[5]
                if slid:
                    inv, moved, _ = c[2]
                    counts[(inv, moved)] -= 1
                    if counts[(inv, moved)] == 0 and counts.get((inv, not moved), 0):
                        conf -= 1
                inv, moved, _ = h[-1]
                counts[(inv, moved)] = counts.get((inv, moved), 0) + 1
                if counts[(inv, moved)] == 1 and counts.get((inv, not moved), 0):
                    conf += 1
                self._contra = (h, n, h[0], h[-1], counts, conf)
                return conf > 0
        counts = {}
        for inv, moved, _ in h:
            counts[(inv, moved)] = counts.get((inv, moved), 0) + 1
        conf = sum(1 for (inv, moved), k in counts.items() if moved and counts.get((inv, False), 0))
        self._contra = (h, n, h[0] if h else None, h[-1] if h else None, counts, conf)
        return conf > 0

    def _p(self, h, cond, now=None):
        m, n = self._get(h, cond, now)
        return (m + 0.5) / (n + 1)

    def _weights(self):
        loss = np.array([h["loss"] for h in self.hyps.values()])
        w = np.exp(-(loss - loss.min()))
        return w / w.sum()

    def efficiency(self):
        """Какая доля ожидаемой информации здесь действительно получается (0..1)."""
        return min(1.0, (self.realized_bits + 0.05) / (self.expected_bits + 0.05))

    def _mixed(self):
        """Беречь есть что, только если опыт видел оба исхода. «Всегда закрыто» (или
        «всегда открыто») — не знание, а его отсутствие: первый же иной исход стирает его
        сразу, как раньше (сейф: новичок ждал бы попыток, которых план, верящий
        в «закрыто», не сделает никогда)."""
        seen = {m for _, m, _ in self.hist}
        return len(seen) == 2

    def _newcomer(self):
        """Та же модель с чистого листа (как после сброса) и счёт потерь против старой."""
        r = copy.copy(self)
        r.hist, r.timed, r.surprise, r.rival, r.track_info = [], False, 0.0, None, False
        r.record = {k: {s: list(v) for s, v in d.items()} for k, d in self.record.items()}
        r.hyps = {name: self._fresh() for name in self.hyps}
        r.marks, r.invented, r._short = set(self.marks), list(self.invented), None
        r.alarm, r.cusum, r.stuck = 0.0, 0.0, 0   # новичок сам тревогу не поднимает
        return {"model": r, "old": 0.0, "new": 0.0, "n": 0}

    def _judge(self, inv, moved, ctx, fresh=False):
        """Попытка при живом новичке: обе модели предсказывают её, новичок учится.
        True — новичок победил и занял место (эта попытка уже учтена в нём)."""
        r = self.rival
        new = r["model"]
        p_old = self.predict(inv, ctx=ctx)[0]
        p_new = new.predict(inv, ctx=ctx)[0]
        if fresh:
            new.learn(inv, moved, ctx)           # новый путь — не довод против прежней модели
            return False
        r["old"] -= np.log(max(1e-9, p_old if moved else 1 - p_old))
        r["new"] -= np.log(max(1e-9, p_new if moved else 1 - p_new))
        r["n"] += 1
        new.learn(inv, moved, ctx)
        lead = r["old"] - r["new"]
        if self.judge:
            d = r.setdefault("d", [])
            d.append(np.log(max(1e-9, p_new if moved else 1 - p_new)) - np.log(max(1e-9, p_old if moved else 1 - p_old)))
            lead = sum(d[-self.judge:])
        if lead >= self.verify * self.size() * (self.wayjudge if (self.way is not None or self.joins) else 1.0):
            self._become(new)
            self.rival = None
            self.changes += 1
            return True
        if r["n"] >= self.window:
            self.rival = None                    # ошибка прогноза, а не перемена
        return False

    _KEEP = ("surprise", "track_info", "resets", "expected_bits", "realized_bits", "changes", "alarm",
             "stuck", "dry", "wet", "archive")

    def _become(self, other):
        """Занять место новичка, сохранив свои счётчики."""
        keep = {k: getattr(self, k) for k in self._KEEP}
        self.__dict__.update(other.__dict__)
        self.__dict__.update(keep)
        self._short = None
        self.cusum = 0.0

    def _roles(self):
        """Части, построенные по прожитому, и их роли."""
        out = []
        if self.rite is not None:
            out.append(("S", self.rite))
        out += [("G", g) for g in self.rite_gs]
        if self.way is not None:
            out.append(("way", self.way))
        out += [("join", j) for j in self.joins]
        return out

    def _note(self, inv, moved, ctx):
        """Записать в счёт ролей, что каждая предсказала до исхода этой попытки."""
        for role, n in self._roles():
            h = self.hyps.get(n)
            if h is None:
                continue
            side = self._p(h, self._cond(n, inv, ctx), ctx["t"]) >= 0.5
            r = self.record.setdefault(role, {True: [0, 0], False: [0, 0]})[side]
            r[0] += moved
            r[1] += 1

    def _calib(self, n, role):
        """Новая постройка (шаг 4.71): прожитое, по которому её строили, весит не больше
        trust попыток на корзину (оно совпадает с ней по построению), а честный счёт её
        роли — до trust попыток той стороны, куда корзина смотрит. Целые числа — их
        читает и C++."""
        h = self.hyps.get(n)
        if h is None or not self.trust:
            return
        rec = self.record.get(role)
        for cond, (m, k, t) in list(h["counts"].items()):
            side = (m + 0.5) / (k + 1) >= 0.5
            if k > self.trust:
                m, k = int(round(m * self.trust / k)), self.trust
            if rec is not None:
                pm, pk = rec[side]
                if pk > self.trust:
                    pm, pk = int(round(pm * self.trust / pk)), self.trust
                m, k = m + pm, k + pk
            h["counts"][cond] = [m, k, t]

    def learn(self, inv, moved, ctx=None, planned=None, trial=False):
        """planned — сколько бит обещал план, который привёл к этой попытке; trial — попытка
        из опыта «по-другому» (шаг 4.69)."""
        self._short = None
        ctx = self._ctx(ctx=ctx)
        ctx = dict(ctx, last=dict(ctx["last"]))
        if "counts" in ctx:
            ctx["counts"] = dict(ctx["counts"])
        now = ctx["t"]
        if self.track_info:
            exp_bits = self.info_gain(inv, ctx=ctx) if planned is None else planned
            w0 = self._weights()
            # сколько узнал на самом деле: точный байесовский сдвиг веры от этого исхода
            lik = np.array([self._p(h, self._cond(n, inv, ctx)) for n, h in self.hyps.items()])
            lik = lik if moved else 1 - lik
            w1 = w0 * lik
            w1 = w1 / w1.sum()
            got = float(np.sum(w1 * np.log2(np.maximum(w1, 1e-12) / np.maximum(w0, 1e-12))))
            self.expected_bits = 0.9 * self.expected_bits + exp_bits
            self.realized_bits = 0.9 * self.realized_bits + max(0.0, got)
        if self.trust and not trial:
            self._note(inv, moved, ctx)
        born = False
        # bypath (шаг 4.69): дверь пустила там, где модель ждала отказа, — у правила «ИЛИ»
        # это другой путь, а не перемена мира: тревогу и удивление будит только отказ
        # там, где путь известен. Перемену правила выдают отказы прежним путём
        fresh = (self.bypath and moved and self.predict(inv, ctx=ctx)[0] < 0.5
                 and (trial or self.way is not None or self._apart(inv, ctx)))
        if self.surprise and not fresh:
            # судят простые гипотезы: почти верная составная («порядок», «И») иначе
            # стирала бы знания раз за разом (в кнопке — 109 сбросов за жизнь)
            p, _ = self.predict(inv, ctx=ctx, simple=self.compose)
            shock = (p if moved else 1 - p) < self.surprise
            if shock and self.grammar:
                # с грамматикой правило часто составное: мир «изменился», только если
                # не угадала и лучшая гипотеза целиком (верная составная — не повод стирать)
                q, _ = self.predict(inv, ctx=ctx)
                shock = (q if moved else 1 - q) < self.surprise
            if self.alarm and self.verify and self._mixed():
                q, _ = self.predict(inv, ctx=ctx)
                q = min(max(q, 1e-9), 1 - 1e-9)
                spent = -math.log(q if moved else 1 - q)
                expect = -(q * math.log(q) + (1 - q) * math.log(1 - q))
                self.cusum = max(0.0, self.cusum + spent - expect)
                if self.cusum >= self.alarm:
                    self.cusum = 0.0
                    r = self.rival
                    if r is not None and r["new"] >= r["old"]:
                        self.rival = None        # новичок устарел: родится заново ниже
                    shock = shock or self.rival is None
            if shock and self.rival is None and self.verify and self._mixed():
                # внимание: клетку стоит изучить заново. Удивившая попытка учит новичка,
                # но в счёт не идёт: по ней его и выбрали (иначе фора ему заранее)
                self.resets += 1
                self.rival = self._newcomer()
                self.rival["model"].learn(inv, moved, ctx)
                born = True
            elif shock and self.rival is None:
                self.resets += 1
                self.hist.clear()
                self.hyps = {name: self._fresh() for name in self.hyps}
                self.timed = False
        if moved:
            self.dry, self.wet, self.dry_nats = 0, self.wet + 1, 0.0
            if self.calm and ctx is not None:
                self.archive[ctx["t"]] = (inv, ctx)
                while len(self.archive) > ARCHIVE:
                    del self.archive[min(self.archive)]
        elif self.wet:
            self.dry += 1
            if self.calm:
                q = min(self.predict(inv, ctx=ctx)[0], 1 - 1e-9)
                self.dry_nats -= math.log(1 - q)
            if self.stuck and self.dry >= self.stuck and self.wet >= WET and self.verify and (
                    not self.calm or self.dry_nats >= self.calm):
                self._become(self._newcomer()["model"])
                self.rival = None
                self.changes += 1
                self.dry, self.dry_nats = 0, 0.0
                if self.calm:                    # шаг 6.6: застой по доводу — смена настоящая:
                    self.archive = {}            # прежние проходы не в счёт
        if self.rival is not None and not born and self._judge(inv, moved, ctx, fresh):
            return
        self.hist.append((inv, moved, ctx))
        if len(self.hist) > 400:
            self.hist.pop(0)
        for name, h in self.hyps.items():
            cond = self._cond(name, inv, ctx)
            p = self._p(h, cond, now)
            h["loss"] = self.decay * h["loss"] - np.log(p if moved else 1 - p)
            self._add(h, cond, moved, now)
        self._short = None
        if self.periods and not self.timed and self._contradiction():
            self.go_timed()
        self.notice(ctx)
        if self.ritual and self.timed and self.grammar and (
                moved or self.learns % 25 == 0 or self._inside_bound(inv, ctx)):
            self._rerite()                       # и раз в 25 попыток: ориентиры новые,
        if self.timed and self.compose:          # проход мог быть до режима времени
            self.learns += 1
            if self.learns % 25 == 0:
                if self.invent and self.grammar and self.learns % 50 == 0:
                    self._invent()
                if self.binarize and self.grammar:
                    self._binarize()
                self._recompose()
                if self.grow and self.grammar and self.learns % 50 == 0:
                    self._grow()
            if self.recall and self.grammar and self.learns % 5 == 0:
                self._recall()

    def notice(self, ctx):
        """События попытки ctx — в гипотезы (в режиме времени): «шаги после X», «X после
        моего прохода», счёт, «Y после X»; ориентиры — в marks. Зовётся из learn и при
        переходе к правилу во времени по аналогии (шаг 4.50): попытка, что была до него,
        иначе не дала бы ни одного ориентира."""
        if self.timed and self.events:         # новые события — новые гипотезы «после X»
            for x in ctx["last"]:
                if ("since", x, self.periods) not in self.hyps:
                    self.add_item(("since", x, self.periods))
                # порядок — для настоящих событий: не «шагнул на пол» (это почти каждый шаг),
                # не сама эта клетка (её проход — точка отсчёта) и не предмет (наступить на
                # ключ = взять его: «порядок» лишь хуже повторял бы «несу ключ»)
                # и только для ориентиров — клеток, которых на карте одна-две (кнопка),
                # а не для еды: «ел после моего прохода» лишь сбивает любопытство
                if (self.compose and x not in (0, ctx.get("me")) and x not in self.hyps
                        and x in ctx.get("rare", (x,)) and ("order", x) not in self.hyps):
                    self.add_item(("order", x))
            if self.compose and self.grammar:
                marks = [x for x in ctx["last"] if x not in (0, ctx.get("me")) and x not in self.hyps
                         and x in ctx.get("rare", (x,))]
                self.marks.update(marks)
                for x in marks:
                    if "counts" in ctx and ("count", x, COUNT) not in self.hyps:
                        self.add_item(("count", x, COUNT))
                    for y in marks:
                        # «Y после X» — то же разбиение опыта, что «X после Y»: одна из двух
                        if x != y and ("after", x, y) not in self.hyps and ("after", y, x) not in self.hyps:
                            self.add_item(("after", x, y))

    def go_timed(self):
        """Предметов мало, чтобы объяснить эту клетку: ищем правило во времени и событиях."""
        self.timed = True
        for k in range(2, self.periods + 1):
            self.add_item(("t", k))
        if self.events:
            for m in (2, 3, 4):
                self.add_item(("try", m))

    def undoubt(self):
        """Сомнение было предварительным: клетка пустила. Если предметами опыт объясним
        (нет противоречий) — назад к простым гипотезам, иначе правило во времени остаётся."""
        if self._contradiction():
            return
        self.timed = False
        for n in [n for n in self.hyps if isinstance(n, tuple)]:
            del self.hyps[n]
        self._short = None

    def novelty(self, inv, x, ctx):
        """Сколько бит даст опыт «с этим в руках, через c шагов после X», если таких
        опытов было n: ≈ ½·log2(1 + 1/(n+1)), как для нового типа клетки."""
        c = self._cond(("since", x, self.periods), inv, ctx)
        if c >= self.periods:
            return 0.0
        n = sum(1 for i, _, cx in self.hist
                if i == inv and self._cond(("since", x, self.periods), i, cx) == c)
        return 0.5 * np.log2(1 + 1 / (n + 1))

    def _n(self, h, cond):
        return self._get(h, cond)[1]

    def info_gain(self, inv, when=None, ctx=None):
        """Сколько бит о том, какая гипотеза верна, даст попытка пройти с этим в руках.
        Это взаимная информация исхода и гипотезы: H(смесь) − среднее H(гипотез).
        Большая, когда правдоподобные гипотезы предсказывают разное."""
        c = self._ctx(when, ctx)
        model = self.gain_model() if "tries" in c else None
        if model is not None:                    # всё на C++ (до бита то же, что ниже)
            g = _nat.plan.gain(model[0], model[1], inv, c["t"], c["tries"], c["last"], c.get("counts"),
                               c.get("me"), 0, False)
            if g is not None:
                return g
        w = self._weights().tolist()
        mix = ent = 0.0
        for wi, h in zip(w, self.hyps):
            p = self._p(self.hyps[h], self._cond(h, inv, c))
            mix += wi * p
            ent += wi * _h2(p)
        return max(0.0, _h2(mix) - ent)

    def _recompose(self, top=5, keep=30):
        """Собрать пары «A и B» из лучших простых гипотез; лишние пары — забыть."""
        atoms = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if n is not None and not (isinstance(n, tuple) and n[0] == "and"))
        # «что в руках × что случилось»: лучшие предметы с лучшими событиями, даже если
        # событие само по себе пока объясняет плохо (оно верно только вместе с предметом).
        # Склейки с фазой цикла или номером попытки не собираем: они подгоняются под
        # прошлое, и ценность плана начинает дёргаться от шага к шагу
        items = [n for _, _, n in atoms if not isinstance(n, tuple)][:2]
        events = [n for _, _, n in atoms if kind(n) in ("since", "order", "after", "count", "prog")][:top]
        pairs = [(a, b) for a in items for b in events]
        if self.grammar:                     # и два события вместе
            pairs += [(a, b) for i, a in enumerate(events) for b in events[i + 1:]]
            # и «время И событие»: лучшая фаза цикла с лучшими событиями
            phases = [n for _, _, n in atoms if kind(n) == "t"][:1]
            pairs += [(a, b) for a in phases for b in events]
        for a, b in pairs:
            if ("and", a, b) not in self.hyps and ("and", b, a) not in self.hyps:
                self.add_item(("and", a, b))
        pairs = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if isinstance(n, tuple) and n[0] == "and")
        for _, _, n in pairs[keep:]:
            del self.hyps[n]
        self._short = None

    def best(self):
        return min(self.hyps.items(), key=lambda kv: kv[1]["loss"])[0]

    def size(self):
        """Из скольких частей правило, в которое верю (без скромности — 1)."""
        if not self.humble:
            return 1
        best = self.best()
        n = sum(len(x[1]) if kind(x) == "all" else 1 for x in parts(best))
        return max(1, n)

    def best_rule(self):
        """Лучшая гипотеза, кроме ритуала (шаг 4.38): ритуал — подмостки, «как было при
        проходах»; правило из частей учится дальше рядом с ним."""
        return min((n for n in self.hyps if kind(n) != "all"), key=lambda n: self.hyps[n]["loss"])

    def rivals(self, margin):
        """Гипотезы, которые отстают от лучшей не больше чем на margin (в натах)."""
        lo = min(h["loss"] for h in self.hyps.values())
        return [(n, h) for n, h in self.hyps.items() if h["loss"] <= lo + margin]

    def mixture(self, inv, ctx, margin):
        """Как учёный, который держит в голове несколько версий: вероятность пройти —
        среднее предсказаний правдоподобных гипотез, взвешенных по тому, как хорошо каждая
        объясняла опыт (а не ответ одной лучшей)."""
        riv = self.rivals(margin)
        lo = min(h["loss"] for _, h in riv)
        w = [np.exp(lo - h["loss"]) for _, h in riv]
        p = [self._p(h, self._cond(n, inv, ctx)) for n, h in riv]
        return float(np.dot(w, p) / sum(w))

    def optimistic(self, inv, ctx, margin):
        """Оптимизм при неопределённости: пустит ли хоть одна правдоподобная гипотеза.
        Ошибку оптимизма исправит сама попытка — гипотеза, что обещала зря, отстанет."""
        return max(self._p(h, self._cond(n, inv, ctx)) for n, h in self.rivals(margin))

    def _shortlist(self, simple):
        """Гипотезы, которые могут повлиять на predict: с потерями не дальше
        no_data + plausible от лучшей. Остальные не могут ни победить (штраф «нет
        опыта» не больше no_data), ни зажечь «стоит проверить» (отстают больше чем на
        plausible) — ответ тот же, а считать в разы меньше. Пересчёт — когда модель учится."""
        if self._short is None:
            self._short = {}
        if simple not in self._short:
            items = [(n, h) for n, h in self.hyps.items()
                     if not (simple and isinstance(n, tuple)
                             and n[0] in ("order", "after", "count", "prog", "and"))]
            lim = min(h["loss"] for _, h in items) + self.no_data + self.plausible + 1e-9
            self._short[simple] = [(n, h) for n, h in items if h["loss"] <= lim]
        return self._short[simple]

    def gain_model(self):
        """Все гипотезы и их веса, скомпилированные для ожидаемых бит на C++ (модель,
        байты весов), или None — тогда биты считаются на Python. Между учёбой не меняются."""
        if _nat.plan is None or self.forget != 1.0:
            return None
        if self._short is None:
            self._short = {}
        if "all" not in self._short:
            m = _nat.plan.compile([(n, h["loss"], h["counts"]) for n, h in self.hyps.items()],
                                  self.no_data, self.plausible)
            self._short["all"] = None if m is None else (m, self._weights().tobytes())
        return self._short["all"]

    def fast(self):
        """Короткий список, скомпилированный в нативное ядро (asi/native), или None —
        тогда предсказание считается на Python. Пересобирается вместе с коротким списком."""
        if _nat.plan is None or self.forget != 1.0:
            return None
        items = self._shortlist(False)
        if "fast" not in self._short:
            self._short["fast"] = _nat.plan.compile([(n, h["loss"], h["counts"]) for n, h in items],
                                                  self.no_data, self.plausible)
        return self._short["fast"]

    def predict(self, inv, when=None, ctx=None, simple=False, vote=False):
        """(вероятность пройти, нужно ли проверить — правдоподобная гипотеза без опыта).
        when / ctx — в какой момент и в какой ситуации будет попытка (для гипотез о времени).
        vote — спрашивает вера (шаг 4.77): при tievote равные по потерям голосуют; план и
        учёба зовут без vote и видят первую из равных, как раньше."""
        c = self._ctx(when, ctx)
        scored = []
        for name, h in self._shortlist(simple):
            cond = self._cond(name, inv, c)
            n = self._n(h, cond)
            scored.append((h["loss"] + (self.no_data if n == 0 else 0), name, h, cond, n))
        best = min(s[0] for s in scored)
        _, name, h, cond, n = min(scored, key=lambda s: s[0])
        if self.tievote and vote:
            tie = [self._p(s[2], s[3]) for s in scored if s[0] <= best + TIE]
            p = sum(tie) / len(tie)
        else:
            p = self._p(h, cond)
        # без режима времени (например, после сброса знаний) «надо проверить» решают
        # простые гипотезы: непроверяемая «фаза» иначе держит флаг вечно — агент
        # ходит через дверь в одной и той же фазе вместо еды
        unsure = any(s[4] < 2 and s[0] - best < self.plausible for s in scored
                     if not (self.clean and not self.timed and isinstance(s[1], tuple)))
        return p, unsure

    def answer(self, inv, ctx=None, simple=False):
        """Какая гипотеза отвечает за прогноз predict (шаг 4.64): (имя, корзина, опыта в
        корзине). Для разбора, почему модель так думает; сам прогноз не меняет."""
        c = self._ctx(None, ctx)
        scored = []
        for name, h in self._shortlist(simple):
            cond = self._cond(name, inv, c)
            n = self._n(h, cond)
            scored.append((h["loss"] + (self.no_data if n == 0 else 0), name, cond, n))
        _, name, cond, n = min(scored, key=lambda s: s[0])
        return name, cond, n

    @staticmethod
    def name_text(n, names):
        if n is None:
            return "ни от чего"
        if not isinstance(n, tuple):
            return f"несу «{names[n]}»"
        if n[0] == "t":
            return f"фаза цикла {n[1]}"
        if n[0] == "since":
            return f"шаги после «{names[n[1]]}»"
        if n[0] == "try":
            return f"номер попытки mod {n[1]}"
        if n[0] == "order":
            return f"«{names[n[1]]}» был после моего прохода"
        if n[0] == "after":
            return f"«{names[n[1]]}» был после «{names[n[2]]}»"
        if n[0] == "count":
            return f"сколько раз «{names[n[1]]}» после моего прохода"
        if n[0] == "prog":
            e, test = n[1], n[2]
            if e[0] in ("lin", "nz"):            # шаг 6.2
                if e[0] == "nz":
                    v = "сколько из " + ", ".join(f"«{names[x]}»" for x in e[1]) + " нажаты"
                else:
                    v = " ".join(("+ " if c > 0 else "− ") + f"«{names[x]}»" for x, c in e[1]).lstrip("+ ")
                    v = "число нажатий " + v
                how = {"ge": "не меньше", "eq": "ровно"}.get(test[0])
                return f"{v} {how} {test[1]} (придумал сам)" if how else f"{v} (придумал сам)"
            if e[0] == "dt":
                b = "моего прохода" if e[2] == "me" else f"«{names[e[2]]}»"
                w = "" if test[1] is None else f" не больше чем на {test[1]} шаг."
                return f"«{names[e[1]]}» позже {b}{w} (придумал сам)"
            return f"число «{names[e[1]]}» после прохода mod {test[1]} (придумал сам)"
        if n[0] == "any":
            return " ИЛИ ".join(f"({Passability.name_text(r, names)})" for r in n[1])
        if n[0] == "all":
            def one(a, lo, hi):
                if not isinstance(a, tuple):
                    return f"несу «{names[a]}»"
                if a[0] == "since":
                    return f"«{names[a[1]]}» не дальше {hi} шагов назад"
                if a[0] == "count":
                    return f"«{names[a[1]]}» после прохода не меньше {lo} раз"
                if a[0] == "after" and not lo:
                    return f"НЕ «{names[a[1]]}» после «{names[a[2]]}»"
                if a[0] == "prog" and a[1][0] == "n":
                    return f"«{names[a[1][1]]}» после прохода {'нечётное' if lo else 'чётное'} число раз"
                if a[0] == "prog" and a[2] == ("val",):     # шаг 6.2: граница выражения
                    v = Passability.name_text(a, names).replace(" (придумал сам)", "")
                    return f"{v} не меньше {lo}" if hi >= BIG else f"{v} не больше {hi}" if lo <= -BIG else f"{v} от {lo} до {hi}"
                return Passability.name_text(a, names)
            return "как при проходах: " + "; ".join(one(*p) for p in n[1])
        if n[0] == "in":
            a, lo, hi = n[1], n[2], n[3]
            if a[0] == "t":
                return f"фаза цикла {a[1]} от {lo} до {hi}"
            if a[0] == "since":
                return f"«{names[a[1]]}» не дальше {hi} шагов назад" + (f" и не ближе {lo}" if lo else "")
            if hi >= a[2]:
                return f"«{names[a[1]]}» после прохода не меньше {lo} раз"
            return f"«{names[a[1]]}» после прохода от {lo} до {hi} раз"
        return f"({Passability.name_text(n[1], names)}) И ({Passability.name_text(n[2], names)})"

    def describe(self, names):
        """Какая гипотеза победила — человеческим языком."""
        name, h = min(self.hyps.items(), key=lambda kv: kv[1]["loss"])
        if isinstance(name, tuple) and name[0] in ("and", "order", "after", "count", "prog", "in", "all", "any"):
            ok = [c for c, v in h["counts"].items() if v[1] and v[0] > v[1] / 2]
            return f"зависит от: {self.name_text(name, names)}; проходимо при {ok}"
        if name is None:
            m = sum(c[0] for c in h["counts"].values())
            n = sum(c[1] for c in h["counts"].values())
            return f"проходимо {100 * m / max(n, 1):.0f}% всегда"
        if isinstance(name, tuple) and name[0] == "since":
            x, k = name[1], name[2]
            open_ = [c for c in range(k + 1) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от события «{names[x]}»: проходимо через {open_} шагов после него"
        if isinstance(name, tuple) and name[0] == "try":
            k = name[1]
            open_ = [c for c in range(k) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от номера попытки: пускает на попытках {open_} (по модулю {k})"
        if isinstance(name, tuple):
            k = name[1]
            open_ = [c for c in range(k) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от времени: цикл {k} шагов, проходимо в фазах {open_}"
        yes = h["counts"][True] if True in h["counts"] else [0, 0]
        no = h["counts"][False] if False in h["counts"] else [0, 0]
        return (f"зависит от «{names[name]}»: с ним {100 * yes[0] / max(yes[1], 1):.0f}%, "
                f"без него {100 * no[0] / max(no[1], 1):.0f}%")
