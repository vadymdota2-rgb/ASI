//! Ритуалы дверей на Rust (шаг 4.57): то же, что `Passability._cond` для ритуала
//! `("all", ((часть, lo, hi), ...))`, но правила разбираются один раз на план, а ожидание
//! у двери перебирается одним вызовом. Результат — бит в бит как на Python: части, которых
//! здесь нет, делают `compile` равным None, и план считает на Python.

use pyo3::prelude::*;

mod aim;
mod ways;
use pyo3::types::{PyDict, PyString, PyTuple};
use std::collections::{HashMap, HashSet};

const NEVER: i64 = -1_000_000_000;

#[derive(Clone, Debug)]
enum Ref {
    Me,
    Mark(i64),
}

#[derive(Clone, Debug)]
enum Test {
    In(Option<i64>), // значение в (0, k]
    Mod(i64),        // значение по модулю m
    Val,             // шаг 6.2: само значение
    Ge(i64),         // не меньше k
    Eq(i64),         // ровно k
}

#[derive(Clone, Debug)]
enum Atom {
    Zero,                      // None: значение 0
    Item(i64),                 // несу предмет
    Phase(i64),                // t mod k
    Since(i64, i64),           // шагов после X, до K
    Try(i64),                  // номер попытки mod m
    Order(i64),                // X после моего прохода
    Count(i64, i64),           // сколько раз X после прохода, до K
    After(i64, i64),           // X после Y
    Dt(Ref, Ref, Test),        // время a минус время b
    N(i64, Test),              // счёт X
    Lin(Vec<(i64, i64)>, Test), // шаг 6.2: Σ c·(счёт x)
    Nz(Vec<i64>, Test),        // сколько из кнопок нажаты хоть раз
    In(Box<Atom>, i64, i64),   // значение части в [lo, hi]
}

/// Значение части: число (да/нет — 1/0) или «не было».
#[derive(Clone, Copy)]
enum V {
    Num(i64),
    Never,
}

struct Ctx<'a> {
    t: i64,
    tries: i64,
    me: i64,
    last: &'a HashMap<i64, i64>,
    counts: &'a HashMap<i64, i64>,
    inv: &'a HashSet<i64>,
}

impl Ctx<'_> {
    fn last(&self, x: i64) -> i64 {
        *self.last.get(&x).unwrap_or(&NEVER)
    }
}

/// Остаток как `%` в Python: знак — как у делителя.
fn pymod(a: i64, b: i64) -> i64 {
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        r + b
    } else {
        r
    }
}

fn test(v: i64, t: &Test) -> i64 {
    match t {
        Test::In(k) => (0 < v && k.is_none_or(|k| v <= k)) as i64,
        Test::Mod(m) => pymod(v, *m),
        Test::Val => v,
        Test::Ge(k) => (v >= *k) as i64,
        Test::Eq(k) => (v == *k) as i64,
    }
}

fn eval(a: &Atom, c: &Ctx) -> V {
    match a {
        Atom::Zero => V::Num(0),
        Atom::Item(x) => V::Num(c.inv.contains(x) as i64),
        Atom::Phase(k) => V::Num(pymod(c.t, *k)),
        Atom::Since(x, k) => V::Num((c.t - c.last(*x)).min(*k)),
        Atom::Try(m) => V::Num(pymod(c.tries, *m)),
        Atom::Order(x) => V::Num((c.last(*x) > c.last(c.me)) as i64),
        Atom::Count(x, k) => V::Num((*c.counts.get(x).unwrap_or(&0)).min(*k)),
        Atom::After(x, y) => V::Num((c.last(*x) > c.last(*y)) as i64),
        Atom::Dt(p, q, t) => {
            let at = |r: &Ref| match r {
                Ref::Me => c.last(c.me),
                Ref::Mark(x) => c.last(*x),
            };
            let (a, b) = (at(p), at(q));
            if a == NEVER || b == NEVER {
                V::Never
            } else {
                V::Num(test(a - b, t))
            }
        }
        Atom::N(x, t) => V::Num(test(*c.counts.get(x).unwrap_or(&0), t)),
        Atom::Lin(ts, t) => V::Num(test(ts.iter().map(|(x, k)| k * c.counts.get(x).unwrap_or(&0)).sum(), t)),
        Atom::Nz(xs, t) => V::Num(test(xs.iter().filter(|x| *c.counts.get(*x).unwrap_or(&0) > 0).count() as i64, t)),
        Atom::In(h, lo, hi) => match eval(h, c) {
            V::Never => V::Num(0),
            V::Num(v) => V::Num((*lo <= v && v <= *hi) as i64),
        },
    }
}

fn int(o: &Bound<PyAny>) -> Option<i64> {
    if o.is_instance_of::<PyString>() {
        return None;
    }
    o.extract::<i64>().ok()
}

fn word(o: &Bound<PyAny>) -> Option<String> {
    o.downcast::<PyString>().ok().map(|s| s.to_string())
}

fn reference(o: &Bound<PyAny>) -> Option<Ref> {
    if word(o).as_deref() == Some("me") {
        return Some(Ref::Me);
    }
    int(o).map(Ref::Mark)
}

fn parse_test(o: &Bound<PyAny>) -> Option<Test> {
    let t = o.downcast::<PyTuple>().ok()?;
    match word(&t.get_item(0).ok()?)?.as_str() {
        "val" if t.len() == 1 => Some(Test::Val),
        "ge" => Some(Test::Ge(int(&t.get_item(1).ok()?)?)),
        "eq" => Some(Test::Eq(int(&t.get_item(1).ok()?)?)),
        "in" => {
            let k = t.get_item(1).ok()?;
            Some(Test::In(if k.is_none() { None } else { Some(int(&k)?) }))
        }
        "mod" => {
            let m = int(&t.get_item(1).ok()?)?;
            if m == 0 {
                None
            } else {
                Some(Test::Mod(m))
            }
        }
        _ => None,
    }
}

fn parse(o: &Bound<PyAny>) -> Option<Atom> {
    if o.is_none() {
        return Some(Atom::Zero);
    }
    let Ok(t) = o.downcast::<PyTuple>() else {
        return int(o).map(Atom::Item);
    };
    let g = |i: usize| t.get_item(i).ok();
    let gi = |i: usize| g(i).and_then(|x| int(&x));
    let nonzero = |v: Option<i64>| v.filter(|m| *m != 0);
    match word(&g(0)?)?.as_str() {
        "t" => Some(Atom::Phase(nonzero(gi(1))?)),
        "since" => Some(Atom::Since(gi(1)?, gi(2)?)),
        "try" => Some(Atom::Try(nonzero(gi(1))?)),
        "order" => Some(Atom::Order(gi(1)?)),
        "count" => Some(Atom::Count(gi(1)?, gi(2)?)),
        "after" => Some(Atom::After(gi(1)?, gi(2)?)),
        "in" => Some(Atom::In(Box::new(parse(&g(1)?)?), gi(2)?, gi(3)?)),
        "prog" => {
            let e = g(1)?;
            let e = e.downcast::<PyTuple>().ok()?;
            let test = parse_test(&g(2)?)?;
            match word(&e.get_item(0).ok()?)?.as_str() {
                "dt" => Some(Atom::Dt(reference(&e.get_item(1).ok()?)?, reference(&e.get_item(2).ok()?)?, test)),
                "n" => Some(Atom::N(int(&e.get_item(1).ok()?)?, test)),
                "lin" => {
                    let ts = e.get_item(1).ok()?;
                    let ts = ts.downcast::<PyTuple>().ok()?;
                    let mut out = Vec::new();
                    for q in ts.iter() {
                        let q = q.downcast::<PyTuple>().ok()?;
                        out.push((int(&q.get_item(0).ok()?)?, int(&q.get_item(1).ok()?)?));
                    }
                    Some(Atom::Lin(out, test))
                }
                "nz" => {
                    let xs = e.get_item(1).ok()?;
                    let xs = xs.downcast::<PyTuple>().ok()?;
                    let mut out = Vec::new();
                    for x in xs.iter() {
                        out.push(int(&x)?);
                    }
                    Some(Atom::Nz(out, test))
                }
                _ => None,
            }
        }
        _ => None, // "and" и прочее: на Python
    }
}

/// Ритуалы, разобранные один раз: каждый — части с отрезками.
#[pyclass]
struct Rules {
    rules: Vec<Vec<(Atom, i64, i64)>>,
}

fn holds(rule: &[(Atom, i64, i64)], c: &Ctx) -> bool {
    rule.iter().all(|(a, lo, hi)| match eval(a, c) {
        V::Never => false,
        V::Num(v) => *lo <= v && v <= *hi,
    })
}

#[pymethods]
impl Rules {
    /// Первое w в 0..n, при котором при t = t0 + w верен хоть один ритуал; None — нет.
    #[pyo3(signature = (inv, last, counts, me, tries, t0, n))]
    #[allow(clippy::too_many_arguments)]
    fn first(
        &self,
        inv: HashSet<i64>,
        last: HashMap<i64, i64>,
        counts: HashMap<i64, i64>,
        me: i64,
        tries: i64,
        t0: i64,
        n: i64,
    ) -> Option<i64> {
        let mut c = Ctx { t: t0, tries, me, last: &last, counts: &counts, inv: &inv };
        for w in 0..n.max(0) {
            c.t = t0 + w;
            if self.rules.iter().any(|r| holds(r, &c)) {
                return Some(w);
            }
        }
        None
    }

    fn __len__(&self) -> usize {
        self.rules.len()
    }
}

/// Одна прошлая попытка у двери: что было в руках и её ситуация (ctx).
struct Situation {
    t: i64,
    tries: i64,
    me: i64,
    last: HashMap<i64, i64>,
    counts: HashMap<i64, i64>,
    inv: HashSet<i64>,
}

fn situation(inv: &Bound<PyAny>, ctx: &Bound<PyDict>) -> PyResult<Situation> {
    let get = |k: &str| ctx.get_item(k);
    let me = match get("me")? {
        Some(v) if !v.is_none() => v.extract::<i64>()?,
        _ => i64::MIN, // нет «меня»: last.get(None) — NEVER
    };
    Ok(Situation {
        t: get("t")?.map_or(Ok(0), |v| v.extract())?,
        tries: get("tries")?.map_or(Ok(0), |v| v.extract())?,
        me,
        last: get("last")?.map_or(Ok(HashMap::new()), |v| v.extract())?,
        counts: get("counts")?.map_or(Ok(HashMap::new()), |v| v.extract())?,
        inv: inv.extract()?,
    })
}

/// Прошлые попытки, переведённые один раз (шаг 4.57): для границ ритуала
/// (`Passability._general`, `_widen`) — какие части ложны в каких попытках.
#[pyclass]
struct Situations {
    items: Vec<Situation>,
}

#[pymethods]
impl Situations {
    /// fails — [(что в руках, ctx)].
    #[new]
    fn new(fails: Vec<(Bound<PyAny>, Bound<PyDict>)>) -> PyResult<Self> {
        let items = fails.iter().map(|(i, c)| situation(i, c)).collect::<PyResult<Vec<_>>>()?;
        Ok(Situations { items })
    }

    /// Для каждой части (часть, lo, hi) — в каких попытках она вне отрезка (или «не было»):
    /// `isinstance(v, str) or not lo <= v <= hi`. None — часть не по силам Rust.
    fn outside(&self, parts: Vec<Bound<PyAny>>) -> Option<Vec<Vec<bool>>> {
        let mut out = Vec::with_capacity(parts.len());
        for p in &parts {
            let p = p.downcast::<PyTuple>().ok()?;
            if p.len() != 3 {
                return None;
            }
            let a = parse(&p.get_item(0).ok()?)?;
            let lo = int(&p.get_item(1).ok()?)?;
            let hi = int(&p.get_item(2).ok()?)?;
            out.push(
                self.items
                    .iter()
                    .map(|s| {
                        let c = Ctx { t: s.t, tries: s.tries, me: s.me, last: &s.last, counts: &s.counts, inv: &s.inv };
                        match eval(&a, &c) {
                            V::Never => true,
                            V::Num(v) => !(lo <= v && v <= hi),
                        }
                    })
                    .collect(),
            );
        }
        Some(out)
    }

    fn __len__(&self) -> usize {
        self.items.len()
    }
}

/// Разобрать ритуалы ("all", ((часть, lo, hi), ...)); None — если хоть один не по силам.
#[pyfunction]
fn compile(rules: Vec<Bound<PyAny>>) -> Option<Rules> {
    let mut out = Vec::with_capacity(rules.len());
    for r in &rules {
        let t = r.downcast::<PyTuple>().ok()?;
        if t.len() != 2 || word(&t.get_item(0).ok()?)?.as_str() != "all" {
            return None;
        }
        let parts = t.get_item(1).ok()?;
        let parts = parts.downcast::<PyTuple>().ok()?;
        let mut rule = Vec::with_capacity(parts.len());
        for p in parts.iter() {
            let p = p.downcast::<PyTuple>().ok()?;
            if p.len() != 3 {
                return None;
            }
            let lo = int(&p.get_item(1).ok()?)?;
            let hi = int(&p.get_item(2).ok()?)?;
            rule.push((parse(&p.get_item(0).ok()?)?, lo, hi));
        }
        out.push(rule);
    }
    Some(Rules { rules: out })
}

#[pymodule]
fn _rules(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_class::<Rules>()?;
    m.add_class::<Situations>()?;
    m.add_class::<ways::Ways>()?;
    m.add_function(wrap_pyfunction!(aim::aim_cover, m)?)?;
    Ok(())
}
