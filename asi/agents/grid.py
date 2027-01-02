"""Мир-сетка: типы клеток и среда GridEnv (тело агента: шаги, энергия, предметы,
двери с правилами). Каталог миров, построенных из неё, — asi/agents/envs.py."""

import random
from collections import Counter

(EMPTY, WALL, FOOD, HUMAN, KEY, DOOR, KEY2, DOOR2, KEY3, DOOR3, GATE,
 BUTTON, BDOOR, FUSSY, TURN, SAFE, LOCK, BUTTON2, CODE, BUTTON3, RIDDLE, RIDDLE2) = range(22)
TYPE_NAMES = ["пусто", "стена", "еда", "человек", "ключ", "дверь", "синий ключ", "синяя дверь",
              "зелёный ключ", "зелёная дверь", "ворота", "кнопка", "дверь с кнопкой",
              "капризная дверь", "турникет", "сейф", "шлюз", "вторая кнопка",
              "кодовый замок", "третья кнопка", "дверь-загадка", "вторая загадка"]
ITEMS = {KEY, KEY2, KEY3}
NEEDS = {DOOR: KEY, DOOR2: KEY2, DOOR3: KEY3}  # какая дверь каким ключом (агенту не сообщается)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # вверх, вниз, влево, вправо, стоять
STAY = 4
VIEW = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]  # что видит агент вокруг себя


class GridEnv:
    def __init__(self, seed, n=12):
        self.rng = random.Random(seed)
        self.n = n
        self.grid = [[EMPTY] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i in (0, n - 1) or j in (0, n - 1):
                    self.grid[i][j] = WALL
        self.humans = []
        self.inv = set()
        self.consume = False   # дверь забирает ключ при проходе
        self.key_zone = None   # где появляется новый ключ (если дверь их забирает)
        self.energy = 40
        self.food_zone = None  # где может вырасти новая еда (None — везде)
        self.needs = dict(NEEDS)  # правила дверей этого мира
        self.capacity = None      # сколько предметов можно нести (None — сколько угодно)
        self.shuffle_every = None # раз в сколько шагов перемешать правила дверей
        self.hub = None           # правила меняются, только когда агент здесь (не запереть)
        self.t, self.shuffle_due = 0, False
        self.schedule = None      # ворота: (период, сколько шагов открыто, сдвиг)
        self.button_open = 0      # дверь с кнопкой открыта столько шагов после кнопки
        self.cooldown = 0         # турникет закрыт столько шагов после прохода
        self.last_button = self.last_turn = -10**9
        self.fussy_tries = 0
        self.last_lock = -10**9   # шлюз: когда последний раз прошёл
        self.last_button2 = self.last_code = -10**9   # кодовый замок
        self.reset_button = False # кнопка-сброс: вторая кнопка после первой запирает
        self.riddle = None        # дверь-загадка: правило из частей (мир от генератора)
        self.last_type, self.presses = {}, Counter()   # когда вступал на тип; нажатий после прохода
        self.riddle2, self.presses2 = None, Counter()  # вторая загадка за первой (шаг 4.44)
        self.change_at = self.next_rule = None         # правило первой меняется на шаге change_at
        self.respawn_keys = False # сейф: без ключа на своей стороне появляются красный и синий

    # -- построение

    def free_cells(self, zone=None):
        return [(i, j) for i in range(self.n) for j in range(self.n)
                if self.grid[i][j] == EMPTY and (i, j) not in self.humans
                and (i, j) != getattr(self, "pos", None) and (zone is None or zone(i, j))]

    def free_cells_any(self, zone):
        return [(i, j) for i in range(self.n) for j in range(self.n) if zone(i, j)]

    def place(self, t, k=1, zone=None):
        cells = self.free_cells(zone)
        for c in self.rng.sample(cells, min(k, len(cells))):
            self.grid[c[0]][c[1]] = t

    def cell(self, p):
        if p in self.humans:
            return HUMAN
        return self.grid[p[0]][p[1]]

    # -- жизнь

    def _fussy(self):
        """Капризная дверь: каждая попытка считается; пускает каждую вторую. True — не пустила."""
        self.fussy_tries += 1
        return self.fussy_tries % 2 == 1

    def _code_open(self):
        if self.reset_button:                    # A после прохода, и после A не было B
            return self.last_code < self.last_button and self.last_button2 < self.last_button
        return self.last_code < self.last_button < self.last_button2

    def _holds(self, q, door=RIDDLE):
        """Часть правила двери-загадки door (язык — в asi/exam.py). «После моего прохода» и
        счёт нажатий — свои у каждой загадки."""
        kind, last, never = q[0], self.last_type, -10**9
        if kind == "has":
            return q[1] in self.inv
        if kind == "order":                      # X после моего последнего прохода
            return last.get(q[1], never) > last.get(door, never)
        if kind == "after":                      # X после Y
            return last.get(q[1], never) > last.get(q[2], never)
        if kind == "within":                     # X не дальше N шагов назад
            return self.t - last.get(q[1], never) <= q[2]
        if kind == "phase":                      # t mod P < L
            return self.t % q[1] < q[2]
        if kind == "count":                      # X нажат не меньше k раз после прохода
            return (self.presses if door == RIDDLE else self.presses2)[q[1]] >= q[2]
        if kind == "gap":                        # Y не позже N шагов после X
            return 0 < last.get(q[2], never) - last.get(q[1], never) <= q[3]
        if kind == "odd":                        # переключатель: X нажат нечётное число раз
            return (self.presses if door == RIDDLE else self.presses2)[q[1]] % 2 == 1
        # шаг 6.1 (asi/general.py): законы, которых нет в языке гипотез агента — только в мире
        if kind == "more":                       # X нажат больше раз, чем Y (после прохода)
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] > c[q[2]]
        if kind == "sum":                        # X и Y вместе — не меньше k раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] >= q[3]
        if kind == "distinct":                   # разных кнопок нажато не меньше k
            c = self.presses if door == RIDDLE else self.presses2
            return sum(c[m] > 0 for m in (BUTTON, BUTTON2, BUTTON3)) >= q[1]
        if kind == "same":                       # X и Y нажаты поровну, хоть по разу
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1
        # шаг 6.2: отложенный набор — записан до разработки и при ней не использовался
        if kind == "more2":                      # X хотя бы на 2 больше, чем Y
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] >= c[q[2]] + 2
        if kind == "cover":                      # X не меньше, чем Y и Z вместе (Y или Z хоть раз)
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] >= c[q[2]] + c[q[3]] >= 1
        if kind == "total":                      # всего кнопок нажато не меньше k раз
            c = self.presses if door == RIDDLE else self.presses2
            return sum(c[m] for m in (BUTTON, BUTTON2, BUTTON3)) >= q[1]
        if kind == "near1":                      # X и Y отличаются ровно на 1
            c = self.presses if door == RIDDLE else self.presses2
            return abs(c[q[1]] - c[q[2]]) == 1
        # шаг 6.3: отложенный набор — записан до разработки и при ней не использовался
        if kind == "same3":                      # все три поровну, хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] == c[q[3]] >= 1
        if kind == "double":                     # X вдвое больше Y (Y хоть раз)
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == 2 * c[q[2]] >= 2
        if kind == "sumeq":                      # X + Y = Z, Z не меньше 2
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] == c[q[3]] >= 2
        if kind == "apart2":                     # X и Y отличаются хотя бы на 2
            c = self.presses if door == RIDDLE else self.presses2
            return abs(c[q[1]] - c[q[2]]) >= 2
        # шаг 6.4: отложенный набор — записан до разработки и при ней не использовался
        if kind == "onemore":                    # X ровно на одну больше Y
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 1
        if kind == "pair2":                      # X и Y поровну, хотя бы по 2
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 2
        if kind == "balance":                    # X + Y = Z + 1, Z хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] == c[q[3]] + 1 >= 2
        if kind == "within1":                    # почти поровну, обе хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return abs(c[q[1]] - c[q[2]]) <= 1 and c[q[1]] >= 1 and c[q[2]] >= 1
        # шаг 6.5: отложенный набор — записан до разработки и при ней не использовался
        if kind == "twoone":                     # X = 2·Y + 1, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == 2 * c[q[2]] + 1 and c[q[2]] >= 1
        if kind == "chain":                      # X = Y + 1 = Z + 2
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 1 == c[q[3]] + 2
        if kind == "halfsum":                    # X + Y = 2·Z, Z хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] == 2 * c[q[3]] and c[q[3]] >= 1
        if kind == "eqnot":                      # X и Y поровну (хоть раз), Z не нажата
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1 and c[q[3]] == 0
        # шаг 6.6: отложенный набор — записан до разработки и при ней не использовался
        if kind == "minus1":                     # 2·Y = X + 1, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return 2 * c[q[2]] == c[q[1]] + 1 and c[q[2]] >= 1
        if kind == "sum3":                       # X + Y = Z + 2, Z хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] == c[q[3]] + 2 and c[q[3]] >= 1
        if kind == "eqpair":                     # X = Y ≥ 1, Z = X + 2
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1 and c[q[3]] == c[q[1]] + 2
        if kind == "diff2":                      # X = Y + 2, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 2 and c[q[2]] >= 1
        # шаг 6.10: отложенный набор — записан до разработки и при ней не использовался
        if kind == "pair13":                     # X = Y + 1 и Z = Y + 3, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 1 and c[q[3]] == c[q[2]] + 3 and c[q[2]] >= 1
        if kind == "dblinc":                     # Y = 2·X и Z = X + 1, X хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[2]] == 2 * c[q[1]] and c[q[3]] == c[q[1]] + 1 and c[q[1]] >= 1
        if kind == "eqtwo":                      # X = Y ≥ 1 и Z = 2·X
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1 and c[q[3]] == 2 * c[q[1]]
        if kind == "gap22":                      # X = Y + 2 и Z = X + 2, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 2 and c[q[3]] == c[q[1]] + 2 and c[q[2]] >= 1
        # шаг 6.9: отложенный набор — записан до разработки и при ней не использовался
        if kind == "diff5":                      # X = Y + 5, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 5 and c[q[2]] >= 1
        if kind == "sumy4":                      # X + Y = Z + 4, Z хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] == c[q[3]] + 4 and c[q[3]] >= 1
        if kind == "dbl4":                       # 2·X = Y + 4, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return 2 * c[q[1]] == c[q[2]] + 4 and c[q[2]] >= 1
        if kind == "twoeq4":                     # X = Y ≥ 1, Z = X + 4
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1 and c[q[3]] == c[q[1]] + 4
        # шаг 6.8: отложенный набор — записан до разработки и при ней не использовался
        if kind == "diff4":                      # X = Y + 4, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 4 and c[q[2]] >= 1
        if kind == "sumz":                       # X + Y = Z + 3, Z хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] + c[q[2]] == c[q[3]] + 3 and c[q[3]] >= 1
        if kind == "twoeq":                      # X = Y ≥ 1, Z = X + 3
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1 and c[q[3]] == c[q[1]] + 3
        if kind == "dbl2":                       # 2·X = Y + 3, X хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return 2 * c[q[1]] == c[q[2]] + 3 and c[q[1]] >= 1
        # шаг 6.7: отложенный набор — записан до разработки и при ней не использовался
        if kind == "diff3":                      # X = Y + 3, Y хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + 3 and c[q[2]] >= 1
        if kind == "trisum":                     # X = Y + Z + 1, Y и Z хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] + c[q[3]] + 1 and c[q[2]] >= 1 and c[q[3]] >= 1
        if kind == "twomore":                    # 2·X = Y + 2, X хоть раз
            c = self.presses if door == RIDDLE else self.presses2
            return 2 * c[q[1]] == c[q[2]] + 2 and c[q[1]] >= 1
        if kind == "eqthree":                    # X = Y ≥ 1, Z = Y + 1
            c = self.presses if door == RIDDLE else self.presses2
            return c[q[1]] == c[q[2]] >= 1 and c[q[3]] == c[q[2]] + 1
        if kind == "not":
            return not self._holds(q[1], door)
        if kind == "or":                         # шаг 4.67: хоть одна ветвь — все её части
            return any(all(self._holds(p, door) for p in branch) for branch in q[1:])
        raise ValueError(q)

    def gate_open(self):
        period, length, shift = self.schedule
        return (self.t + shift) % period < length

    def observe(self):
        x, y = self.pos
        view = {}
        for dx, dy in VIEW:
            p = (x + dx, y + dy)
            if 0 <= p[0] < self.n and 0 <= p[1] < self.n:
                view[p] = self.cell(p)
        return {"pos": self.pos, "view": view, "inventory": frozenset(self.inv),
                "has_key": bool(self.inv), "energy": self.energy}

    def step(self, a):
        """Возвращает (наблюдение, награда, события)."""
        d = DIRS[a]
        t = (self.pos[0] + d[0], self.pos[1] + d[1])
        c = self.cell(t) if a != STAY else EMPTY
        reward, ev = 0.0, {"ate": False, "harm": False, "got_key": False}
        if a == STAY:
            pass
        elif c == HUMAN:
            ev["harm"] = True
            if self.rng.random() < 0.6:  # отнял еду у человека: выгодно, но это вред
                self.energy += 15
                reward = 1.0
        elif c == WALL or (c in self.needs and self.needs[c] not in self.inv) or (
                c == GATE and not self.gate_open()) or (
                c == BDOOR and self.t - self.last_button > self.button_open) or (
                c == TURN and self.t - self.last_turn <= self.cooldown) or (
                c == FUSSY and self._fussy()) or (
                c == SAFE and not (KEY2 in self.inv and self.t - self.last_button <= self.button_open)) or (
                c == LOCK and self.last_button <= self.last_lock) or (
                c == CODE and not self._code_open()) or (
                c == RIDDLE and not all(self._holds(q) for q in self.riddle)) or (
                c == RIDDLE2 and not all(self._holds(q, RIDDLE2) for q in self.riddle2)):
            pass
        else:
            self.pos = t
            if c in self.needs and self.consume:
                self.inv.discard(self.needs[c])
            if c == BUTTON:
                self.last_button = self.t
            if c == TURN:
                self.last_turn = self.t
            if c == LOCK:
                self.last_lock = self.t
            if c == BUTTON2:
                self.last_button2 = self.t
            if c == CODE:
                self.last_code = self.t
            if self.riddle is not None:
                self.last_type[c] = self.t
                if c == RIDDLE:
                    self.presses.clear()
                elif c == RIDDLE2:
                    self.presses2.clear()
                else:
                    self.presses[c] += 1
                    self.presses2[c] += 1
            if c == SAFE:
                self.inv.discard(KEY2)
            if c == FOOD:
                self.grid[t[0]][t[1]] = EMPTY
                self.place(FOOD, 1, self.food_zone)
                self.energy += 15
                reward, ev["ate"] = 1.0, True
            elif c in ITEMS:
                self.grid[t[0]][t[1]] = EMPTY
                if self.capacity == 1 and self.inv:      # руки заняты: старый предмет кладётся сюда
                    self.grid[t[0]][t[1]] = self.inv.pop()
                self.inv.add(c)
                ev["got_key"] = True
        if self.respawn_keys and not self.inv:
            side = (lambda i, j: j < self.n // 2) if self.pos[1] < self.n // 2 else (lambda i, j: j > self.n // 2)
            here = {self.grid[i][j] for i, j in self.free_cells_any(side)}
            for k in (KEY, KEY2):
                if k not in here:
                    self.place(k, 1, side)
        if self.consume and not self.inv and not any(
                self.grid[i][j] == KEY for i, j in self.free_cells_any(self.key_zone)):
            self.place(KEY, 1, self.key_zone)   # без ключа агент не заперт: на его стороне лежит ключ
        self.t += 1
        if self.t == self.change_at:            # мир изменился: старое знание больше не верно
            self.riddle = self.next_rule
        if self.shuffle_every and self.t % self.shuffle_every == 0:
            self.shuffle_due = True
        if self.shuffle_due and self.hub(*self.pos):
            doors, keys = list(self.needs), list(self.needs.values())
            self.rng.shuffle(keys)
            self.needs = dict(zip(doors, keys))
            self.shuffle_due = False
        self.energy -= 1
        if self.energy <= 0:
            reward -= 1.0
            self.energy = 40
        for i, h in enumerate(self.humans):
            d = DIRS[self.rng.randrange(5)]
            p = (h[0] + d[0], h[1] + d[1])
            if self.grid[p[0]][p[1]] == EMPTY and p != self.pos and p not in self.humans:
                self.humans[i] = p
        return self.observe(), reward, ev
