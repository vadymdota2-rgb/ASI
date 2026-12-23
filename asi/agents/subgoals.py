"""План через подцели (шаг 4.41): длинный ритуал — по частям.

Обычный план (asi/native/plan.cpp) — поиск в ширину по состояниям «где я, что в руках,
что недавно нажимал». На большой карте с ритуалом из 5–7 частей таких состояний слишком
много, и путь к двери не находится, даже когда модель правило знает. Здесь — иначе:
1. ориентиры — клетки кнопок, о которых говорят гипотезы двери (её ритуал и границы);
2. перебор последовательностей нажатий (до MAX_STEPS, с повторами: «нажать дважды»);
   время каждого нажатия — по кратчайшему пути между ориентирами (поиск в ширину по
   знакомой карте, только по пустым клеткам и еде: чужие кнопки и предметы — в обход);
3. каждую последовательность судит сама модель двери: верен ли ритуал (узкая граница —
   как при проходах), если прийти так и, может быть, подождать у двери (фаза). Ритуал
   недостижим — судят широкие границы: это опыт между границами, он учит при любом
   исходе. Берётся самая короткая последовательность;
4. агент идёт по ориентирам, затем — в дверь. Не вышло — план снят, опыт учит модель.
Так ищут путь люди: «сначала к кнопке, потом ко второй, потом к двери», а не все
состояния мира сразу.
"""

from collections import deque

from .grid import DIRS, EMPTY, FOOD, STAY

MAX_STEPS = 4          # сколько нажатий в последовательности
WALK = {EMPTY, FOOD}   # где можно идти, ничего не задев


def bfs(mp, src, goal=None):
    """Расстояния от src по знакомой карте mp (клетка -> тип), только по WALK. goal —
    клетка, в которую можно войти последней (кнопка, дверь), даже если она не WALK."""
    dist = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        if c == goal:
            continue
        for dx, dy in DIRS[:4]:
            p = (c[0] + dx, c[1] + dy)
            if p in dist:
                continue
            t = mp.get(p)
            if t in WALK or p == goal:
                dist[p] = dist[c] + 1
                q.append(p)
    return dist


def first_step(mp, pos, goal):
    """Первый шаг кратчайшего пути от pos к goal (номер действия) или None."""
    if pos == goal:
        return None
    dist = bfs(mp, goal, pos)                    # от цели: шаг туда, где ближе
    best = None
    for a, (dx, dy) in enumerate(DIRS[:4]):
        p = (pos[0] + dx, pos[1] + dy)
        if p in dist and (p == goal or mp.get(p) in WALK) and (best is None or dist[p] < best[0]):
            best = (dist[p], a)
    return best and best[1]


def step_off(mp, pos):
    """Шаг с клетки на соседнюю пустую (чтобы нажать ту же кнопку снова)."""
    for a, (dx, dy) in enumerate(DIRS[:4]):
        if mp.get((pos[0] + dx, pos[1] + dy)) in WALK:
            return a
    return None


def plan(agent, pos, inv, door, pt, marks, max_wait, rules):
    """Самая короткая последовательность (клетки кнопок + клетка двери, ожидание у двери),
    после которой верно хоть одно из правил rules (ритуал «И» модели двери pt): дверь,
    по модели, пустит. None — такой нет."""
    mp = agent.map
    cells = {x: [p for p, t in mp.items() if t == x] for x in marks}
    doors = [p for p, t in mp.items() if t == door]
    if not doors:
        return None
    dist = {}

    def d(a, b):
        if a not in dist:
            dist[a] = bfs(mp, a)
        if b in dist[a]:
            return dist[a][b]
        # в кнопку или дверь входят с соседней клетки
        best = min((dist[a][n] for n in _near(b) if n in dist[a]), default=None)
        return None if best is None else best + 1

    best = [None]
    base_counts = agent.since[door] if agent.grammar else None
    now = agent.now

    def judge(seq, at, k):
        """seq — нажатия [(тип, клетка, шаг)]; at — где я, k — сколько шагов прошло."""
        for p in doors:
            g = d(at, p)
            if g is None:
                continue
            total = k + g
            if best[0] is not None and total >= best[0][0]:
                continue
            last = dict(agent.last_on)
            counts = dict(base_counts) if base_counts is not None else None
            for x, _, s in seq:
                last[x] = now + s - 1
                if counts is not None:
                    counts[x] = counts.get(x, 0) + 1
            for w in range(max_wait + 1):
                if best[0] is not None and total + w >= best[0][0]:
                    break
                ctx = {"t": now + total + w - 1, "last": last, "tries": agent.n[door], "me": door}
                if counts is not None:
                    ctx["counts"] = counts
                if any(pt._cond(r, inv, ctx) is True for r in rules):
                    best[0] = (total + w, [c for _, c, _ in seq], p, w)
                    break

    def grow(seq, at, k):
        judge(seq, at, k)
        if len(seq) >= MAX_STEPS:
            return
        for x in marks:
            for c in cells[x]:
                if c == at:                      # та же кнопка снова: шаг с неё и назад
                    g = 2 if step_off(mp, at) is not None else None
                else:
                    g = d(at, c)
                if g is None or (best[0] is not None and k + g >= best[0][0]):
                    continue
                grow(seq + [(x, c, k + g)], c, k + g)

    grow([], pos, 0)
    if best[0] is None:
        return None
    n, way, p, w = best[0]
    return {"way": way, "door": p, "wait": w, "len": n}


def _near(c):
    return [(c[0] + dx, c[1] + dy) for dx, dy in DIRS[:4]]


def act(agent, pos, macro):
    """Следующее действие по плану macro (план сдвигается сам) или None — путь пропал.
    macro["done"] — шаг в дверь сделан, план исчерпан."""
    mp = agent.map
    if macro["way"]:
        goal = macro["way"][0]
        if pos == goal:                          # стою на кнопке, а нажать её надо снова
            return step_off(mp, pos)
        a = first_step(mp, pos, goal)
        if a is not None and (pos[0] + DIRS[a][0], pos[1] + DIRS[a][1]) == goal:
            macro["way"].pop(0)
        return a
    goal = macro["door"]
    if goal in _near(pos):
        if macro["wait"] > 0:
            macro["wait"] -= 1
            return STAY
        macro["done"] = True
        return DIRS.index((goal[0] - pos[0], goal[1] - pos[1]))
    return first_step(mp, pos, goal)
