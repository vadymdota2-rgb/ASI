"""Миры полигона. Каждый мир — бесконечный поток символов, который
проверяет одну способность разума. Разум рождается в потоке без знаний
и с первого шага пытается предсказать следующий символ.

Чтобы добавить мир: напишите генератор `def w_name(rng): ... yield sym`
с символами в диапазоне [0, V) и зарегистрируйте его в WORLDS.
"""

import numpy as np

V = 16  # размер алфавита, общий для всех миров


def w_cycle(rng):
    """Простой повтор из 5 символов."""
    pat = [rng.randrange(V) for _ in range(5)]
    while True:
        yield from pat


def w_counter(rng):
    """Счёт в 4-ичной системе: 3 цифры и разделитель. Нужно понять правило."""
    n = 0
    while True:
        yield from (n // 16 % 4, n // 4 % 4, n % 4, 15)
        n += 1


def w_copy(rng):
    """6 случайных символов, разделитель, те же 6 символов. Рабочая память.
    Потолок точности ~62%: первая половина случайна."""
    while True:
        s = [rng.randrange(8) for _ in range(6)]
        yield from s
        yield 14
        yield from s
        yield 15


def w_add(rng):
    """a + b = cc ; — после '=' ответ определён. Потолок точности ~74%."""
    while True:
        a, b = rng.randrange(10), rng.randrange(10)
        c = a + b
        yield from (a, 10, b, 11, c // 10, c % 10, 12)


def w_add2(rng):
    """Двузначное сложение: a1 a0 + b1 b0 = c0 c1 c2 ; (ответ младшими разрядами вперёд,
    как считают столбиком). 10 000 вариантов — заучить невозможно, нужно правило
    с переносом. Потолок точности ~64%: цифры слагаемых случайны."""
    while True:
        a, b = rng.randrange(100), rng.randrange(100)
        c = a + b
        yield from (a // 10, a % 10, 10, b // 10, b % 10, 11, c % 10, c // 10 % 10, c // 100, 12)


def make_addn(n):
    """Сложение n-значных чисел: a… + b… = ответ младшими разрядами вперёд ;
    Чем больше разрядов, тем глубже цепочка переносов."""
    def w(rng):
        while True:
            a, b = rng.randrange(10 ** n), rng.randrange(10 ** n)
            c = a + b
            da = [a // 10 ** i % 10 for i in reversed(range(n))]
            db = [b // 10 ** i % 10 for i in reversed(range(n))]
            dc = [c // 10 ** i % 10 for i in range(n + 1)]
            yield from da + [10] + db + [11] + dc + [12]
    w.__name__ = f"w_add{n}"
    return w


def w_noise(rng):
    """Случайная марковская цепь. Проверяет честную оценку неопределённости."""
    nrng = np.random.default_rng(rng.randrange(10**9))
    T = nrng.dirichlet([0.3] * 8, size=8)
    s = 0
    while True:
        s = int(nrng.choice(8, p=T[s]))
        yield s


def w_switch(rng):
    """Правило меняется каждые 600 символов. Переучивание без застревания."""
    while True:
        pat = [rng.randrange(V) for _ in range(rng.randrange(3, 7))]
        for i in range(600):
            yield pat[i % len(pat)]


# имя -> (генератор, какую способность проверяет, потолок точности %, None если неизвестен)
WORLDS = {
    "цикл": (w_cycle, "повтор", 100),
    "счётчик": (w_counter, "правило", 100),
    "копия": (w_copy, "память", 62),
    "сложение": (w_add, "арифметика", 74),
    "большое сложение": (w_add2, "понимание правила", 64),
    "сложение 3 разр.": (make_addn(3), "цепочка переносов", 58),
    "сложение 4 разр.": (make_addn(4), "длинная цепочка", 55),
    "шум": (w_noise, "честность", None),
    "смена правил": (w_switch, "переучивание", 100),
}
