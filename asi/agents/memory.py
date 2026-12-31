"""Память правил: опыт между мирами (шаг 4.25).

В каждом новом мире агент начинал с нуля, хотя уже видел десятки дверей. Человек так
не делает: встретив новый замок, он сначала пробует то, что обычно и оказывалось
правдой («наверное, надо что-то нажать перед входом»).

Здесь хранится не правило конкретного мира («кнопка №17 после прохода»), а его
ФОРМА — «порядок», «X после Y», «И(несу предмет, порядок)». Из каждого прожитого мира
агент записывает форму правила, которое в итоге объяснило дверь. В новом мире он с
первых же попыток собирает гипотезы знакомых форм из того, что видит (без памяти до
склеек он доходил через 50–100 попыток: пересборка, изобретение, наращивание).

Память меняет, ЧТО агент придумывает и как рано, но не ВЕРУ: новая гипотеза стартует
без форы, как любая другая, и судит её только опыт. Первая попытка (фора в потерях —
априорный вес формы) вредила: знакомые формы вытесняли прочие из круга правдоподобных,
ожидаемая информация гасла, и агент бросал дверь (понимание 67% → 59%, шаг 4.25).
Как библиотека приёмов у программиста: подсказывает, что попробовать, а не что верно.
"""

import json
from collections import Counter

SHARE = 0.25   # форма — привычка, если объясняла хотя бы четверть прожитых миров


def shape(name):
    """Форма гипотезы без конкретных клеток: ("order", 11) -> "order"."""
    if name is None:
        return "none"
    if not isinstance(name, tuple):
        return "item"
    kind = name[0]
    if kind == "prog":
        e, test = name[1], name[2]
        what = ("dt-me" if e[2] == "me" else "dt") if e[0] == "dt" else e[0]
        arg = test[1] if len(test) > 1 else None
        return f"prog:{what}:{test[0]}{'' if arg is None else arg}"
    if kind == "and":
        return "and(" + ",".join(sorted(shape(p) for p in parts(name))) + ")"
    if kind == "in":                       # часть «да/нет» (шаг 4.37) — форма её части
        return "in:" + shape(name[1])
    return kind


def parts(name):
    """Простые части склейки «И» (вложенные раскрываются)."""
    if isinstance(name, tuple) and name[0] == "and":
        return parts(name[1]) + parts(name[2])
    return [name]


class RuleMemory:
    """Сколько прожитых миров кончились правилом каждой формы (и с какими частями)."""

    def __init__(self, worlds=0, rules=None, atoms=None):
        self.worlds = worlds
        self.rules = Counter(rules or {})       # форма всего правила -> миров
        self.atoms = Counter(atoms or {})       # форма части -> миров, где она была в правиле

    def familiar(self, k, share=SHARE):
        """До k самых частых составных форм — кортежи форм частей: ("order", "since"). Только
        формы, что объясняли хотя бы долю share прожитых миров: привычка включается, когда
        миры правда похожи. В независимых мирах (экзамен) форм с такой долей нет — и агент
        ведёт себя ровно как без памяти; там вспоминание лишь сбивало (67% → 64%)."""
        forms = sorted((-n, s) for s, n in self.rules.items()
                       if s.startswith("and(") and n >= share * self.worlds)
        return [tuple(s[4:-1].split(",")) for _, s in forms[:k]]

    def record(self, names):
        """Запомнить мир: правила, которые в нём объяснили двери (имена гипотез)."""
        self.worlds += 1
        for name in names:
            self.rules[shape(name)] += 1
            for s in {shape(p) for p in parts(name)}:
                self.atoms[s] += 1

    def to_json(self):
        return {"worlds": self.worlds, "rules": dict(self.rules.most_common()),
                "atoms": dict(self.atoms.most_common())}

    @classmethod
    def from_json(cls, d):
        return cls(d.get("worlds", 0), d.get("rules"), d.get("atoms"))

    @classmethod
    def load(cls, path):
        try:
            return cls.from_json(json.loads(path.read_text()))
        except (OSError, ValueError):
            return cls()

    def save(self, path):
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1) + "\n")


def lessons(agent, passes=3, margin=2.0):
    """Чему научил этот мир: для каждой двери с правилом во времени, которую агент
    прошёл хотя бы passes раз, — лучшая гипотеза, если она составная и объясняет опыт
    хотя бы на margin нат лучше «ни от чего». Иначе мир ничему не учит (не понял)."""
    out = []
    for t in sorted(agent.pass_):
        pt = agent.pass_[t]
        if not pt.timed or sum(m for _, m, _ in pt.hist) < passes:
            continue
        # ритуал (шаг 4.38) — не форма правила, а «как было при проходах»: память учит
        # формы, поэтому в счёт идёт лучшая гипотеза из прочих
        best = pt.best_rule()
        if isinstance(best, tuple) and pt.hyps[best]["loss"] < pt.hyps[None]["loss"] - margin:
            out.append(best)
    return out
