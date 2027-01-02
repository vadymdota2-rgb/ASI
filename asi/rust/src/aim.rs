//! Покрытие опытов-догадок на Rust (шаг 6.10): `CausalAgent._aim_cover`. Для каждой
//! догадки — счёт, который даст кратчайший заход к ней (`_aim_fit`, тот же поиск, что на
//! Python, до выбора среди равных), сумма весов всех догадок, верных при этом счёте, и
//! оценка длины захода (`_aim_far`). Результат — бит в бит как на Python (tests/test_pairs.py).

use pyo3::prelude::*;
use std::collections::HashMap;

type Expr = Vec<(usize, i64)>; // (кнопка — номер в marks, коэффициент), по возрастанию кнопки

/// `_aim_coins`: Σ c·cnt = v, cnt ≥ lo, меньше всего прибавок (поиск в ширину по сумме).
/// cnt — на месте (lo на входе); false — решения нет.
fn coins(e: &Expr, v: i64, cnt: &mut [i64]) -> bool {
    let gap = v - e.iter().map(|&(x, k)| k * cnt[x]).sum::<i64>();
    if gap == 0 {
        return true;
    }
    let bound = gap.abs() + 2 * e.iter().map(|&(_, k)| k.abs()).max().unwrap_or(0);
    let width = (2 * bound + 1) as usize;
    let at = |t: i64| (t + bound) as usize;
    let mut prev: Vec<Option<(i64, usize)>> = vec![None; width];
    let mut seen = vec![false; width];
    seen[at(0)] = true;
    let mut n = 1i64;
    let mut front = vec![0i64];
    while !front.is_empty() && !seen[at(gap)] {
        let mut nxt = Vec::new();
        for &s in &front {
            for &(x, k) in e {
                let t = s + k;
                if t.abs() <= bound && !seen[at(t)] {
                    seen[at(t)] = true;
                    prev[at(t)] = Some((s, x));
                    n += 1;
                    nxt.push(t);
                }
            }
        }
        front = nxt;
        if n > 4 * bound + 8 {
            break;
        }
    }
    if !seen[at(gap)] {
        return false;
    }
    let mut s = gap;
    while s != 0 {
        let (p, x) = prev[at(s)].unwrap();
        cnt[x] += 1;
        s = p;
    }
    true
}

/// `_aim_fit`: наименьший счёт cnt ≥ lo, при котором верны равенства g (одно или два);
/// cnt — на месте (lo на входе).
fn fit(g: &[(usize, i64)], exprs: &[Expr], cnt: &mut Vec<i64>, total: i64) -> bool {
    if g.len() == 1 {
        return coins(&exprs[g[0].0], g[0].1, cnt);
    }
    let (a, u) = (&exprs[g[0].0], g[0].1);
    let (b, w) = (&exprs[g[1].0], g[1].1);
    let z = a.iter().map(|&(x, _)| x).find(|x| b.iter().any(|&(y, _)| y == *x));
    let Some(z) = z else {
        // независимые: каждое — отдельно; второе решается от lo и берётся поверх первого
        // целиком, как {**ca, **cb} на Python
        let lo = cnt.clone();
        if !coins(a, u, cnt) {
            return false;
        }
        let mut cb = lo;
        if !coins(b, w, &mut cb) {
            return false;
        }
        for &(x, _) in a.iter().chain(b.iter()) {
            cnt[x] = cb[x];
        }
        return true;
    };
    let lo = cnt.clone();
    let mut best: Option<(i64, [(usize, i64); 3])> = None;
    for vz in lo[z]..=lo[z] + total {
        let mut got = [(z, vz); 3];
        let mut ok = true;
        for (k, (e, v)) in [(a, u), (b, w)].into_iter().enumerate() {
            let cz = e.iter().find(|&&(x, _)| x == z).unwrap().1;
            let &(y, cy) = e.iter().find(|&&(x, _)| x != z).unwrap();
            let r = v - cz * vz;
            if r.rem_euclid(cy) != 0 || r.div_euclid(cy) < lo[y] {
                ok = false;
                break;
            }
            got[k + 1] = (y, r.div_euclid(cy));
        }
        if ok {
            let t: i64 = got.iter().map(|&(x, c)| c - lo[x]).sum();
            if best.map_or(true, |b| t < b.0) {
                best = Some((t, got));
            }
        }
        if let Some(b) = best {
            if vz - lo[z] > b.0 {
                break;
            }
        }
    }
    match best {
        None => false,
        Some((_, got)) => {
            for (x, c) in got {
                cnt[x] = c;
            }
            true
        }
    }
}

/// `_aim_far`: оценка снизу, сколько нажатий до догадки.
fn far(g: &[(usize, i64)], exprs: &[Expr], now: &[i64]) -> i64 {
    let mut out = 0;
    for &(j, v) in g {
        let e = &exprs[j];
        out += e.iter().map(|&(x, _)| now[x].max(1) - now[x]).sum::<i64>();
        let gap = v - e.iter().map(|&(x, c)| c * now[x].max(1)).sum::<i64>();
        let step = e.iter().filter(|&&(_, c)| c * gap > 0).map(|&(_, c)| c.abs()).max().unwrap_or(1);
        out += (gap.abs() + step - 1) / step;
    }
    out
}

/// Для каждой догадки: (сумма весов догадок, верных при счёте её захода, или −1 — захода
/// нет (нет решения или больше total нажатий); оценка длины захода).
#[pyfunction]
pub fn aim_cover(now: Vec<i64>, exprs: Vec<Expr>, guesses: Vec<Vec<(usize, i64)>>, weights: Vec<f64>, total: i64) -> Vec<(f64, i64)> {
    // догадки по первому равенству: (выражение, значение) → номера догадок по порядку
    let mut by: HashMap<(usize, i64), Vec<usize>> = HashMap::new();
    for (i, h) in guesses.iter().enumerate() {
        by.entry(h[0]).or_default().push(i);
    }
    let mut out = Vec::with_capacity(guesses.len());
    let mut hits: Vec<usize> = Vec::new();
    let mut vs: Vec<Option<i64>> = vec![None; exprs.len()];
    for g in &guesses {
        let d = far(g, &exprs, &now);
        let mut p = now.clone();
        for &(j, _) in g {
            for &(x, _) in &exprs[j] {
                p[x] = now[x].max(1);
            }
        }
        let ok = fit(g, &exprs, &mut p, total);
        if !ok || p.iter().zip(&now).map(|(c, n)| c - n).sum::<i64>() > total {
            out.push((-1.0, d));
            continue;
        }
        for (j, e) in exprs.iter().enumerate() {
            vs[j] = if e.iter().all(|&(x, _)| p[x] > 0) { Some(e.iter().map(|&(x, c)| c * p[x]).sum()) } else { None };
        }
        hits.clear();
        for (j, v) in vs.iter().enumerate() {
            let Some(v) = v else { continue };
            if let Some(list) = by.get(&(j, *v)) {
                for &i in list {
                    if guesses[i][1..].iter().all(|&(k, w)| vs[k] == Some(w)) {
                        hits.push(i);
                    }
                }
            }
        }
        hits.sort_unstable(); // сумма — в порядке догадок, как на Python
        out.push((hits.iter().fold(0.0, |a, &i| a + weights[i]), d));
    }
    out
}
