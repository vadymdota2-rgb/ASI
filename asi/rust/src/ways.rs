//! Пути «ИЛИ» на Rust (шаг 4.76): жадный рост группы проходов из `Passability._ways` —
//! `_Vals.inside` для каждого кандидата в группу. Таблицы значений частей при проходах и
//! отказах приходят из Python один раз (байты numpy), рост — одним вызовом. Результат —
//! бит в бит как на Python (сравнения с NaN ложны, как в numpy).

use pyo3::prelude::*;

fn floats(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()
}

/// Таблицы `_Vals`: части-кандидаты (вид, марки, предел) × проходы / отказы.
#[pyclass]
pub struct Ways {
    c: usize,
    n: usize,
    f: usize,
    d: usize,
    vp: Vec<f64>,
    vf: Vec<f64>,
    dp: Vec<f64>,
    df: Vec<f64>,
    pp: Vec<bool>, // марка × проход: была ли марка вообще
    kind: Vec<u8>, // 0 — «да» / нечётно, 1 — равно, 2 — не больше предела, 3 — не меньше
    ax: Vec<usize>,
    ay: Vec<usize>,
    lim: Vec<f64>,
}

impl Ways {
    /// `_Vals.inside(mask)`: Some(есть ли отказ внутри ритуала группы) или None — ритуала нет.
    fn inside(&self, mask: &[bool]) -> Option<bool> {
        let cols: Vec<usize> = (0..self.n).filter(|&j| mask[j]).collect();
        let mut out = vec![true; self.f];
        let mut parts = 0;
        for i in 0..self.c {
            let row = &self.vp[i * self.n..(i + 1) * self.n];
            if cols.iter().any(|&j| row[j].is_nan()) {
                continue;
            }
            let lo = cols.iter().map(|&j| row[j]).fold(f64::INFINITY, f64::min);
            let hi = cols.iter().map(|&j| row[j]).fold(f64::NEG_INFINITY, f64::max);
            let fr = &self.vf[i * self.f..(i + 1) * self.f];
            let keep: Option<Box<dyn Fn(f64) -> bool>> = match self.kind[i] {
                0 if lo == 1.0 => Some(Box::new(|v| v == 1.0)),
                1 if lo == hi
                    && (lo != 0.0
                        || (cols.iter().all(|&j| self.pp[self.ax[i] * self.n + j])
                            && cols.iter().all(|&j| self.pp[self.ay[i] * self.n + j]))) =>
                {
                    Some(Box::new(move |v| v == lo))
                }
                2 if hi < self.lim[i] => Some(Box::new(move |v| v <= hi)),
                3 if lo > 0.0 => Some(Box::new(move |v| v >= lo)),
                _ => None,
            };
            if let Some(k) = keep {
                for (o, &v) in out.iter_mut().zip(fr) {
                    *o = *o && k(v);
                }
                parts += 1;
            }
        }
        for i in 0..self.d {
            let row = &self.dp[i * self.n..(i + 1) * self.n];
            if cols.iter().all(|&j| !row[j].is_nan() && row[j] > 0.0 && row[j] <= 32.0) {
                let hi = cols.iter().map(|&j| row[j]).fold(f64::NEG_INFINITY, f64::max);
                let fr = &self.df[i * self.f..(i + 1) * self.f];
                for (o, &v) in out.iter_mut().zip(fr) {
                    *o = *o && v > 0.0 && v <= hi;
                }
                parts += 1;
            }
        }
        if parts == 0 {
            None
        } else {
            Some(out.iter().any(|&x| x))
        }
    }
}

#[pymethods]
impl Ways {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        c: usize, n: usize, f: usize, d: usize,
        vp: &[u8], vf: &[u8], dp: &[u8], df: &[u8], pp: &[u8],
        kind: Vec<u8>, ax: Vec<usize>, ay: Vec<usize>, lim: Vec<f64>,
    ) -> PyResult<Self> {
        let w = Ways {
            c, n, f, d,
            vp: floats(vp), vf: floats(vf), dp: floats(dp), df: floats(df),
            pp: pp.iter().map(|&b| b != 0).collect(),
            kind, ax, ay, lim,
        };
        if w.vp.len() != c * n || w.vf.len() != c * f || w.dp.len() != d * n || w.df.len() != d * f
            || w.kind.len() != c || w.ax.len() != c || w.ay.len() != c || w.lim.len() != c
        {
            return Err(pyo3::exceptions::PyValueError::new_err("размеры таблиц не сходятся"));
        }
        Ok(w)
    }

    /// Рост группы от прохода seed среди allowed (как `grow` в `_ways`): кандидаты — по
    /// числу частей, где они отличаются от seed (NaN = −1), устойчиво; кандидат входит,
    /// если ритуал группы с ним есть и отказов внутри нет.
    fn grow(&self, seed: usize, allowed: Vec<bool>) -> PyResult<Vec<bool>> {
        if seed >= self.n || allowed.len() != self.n {
            return Err(pyo3::exceptions::PyValueError::new_err("seed или allowed не по размеру"));
        }
        let x = |i: usize, j: usize| {
            let v = self.vp[i * self.n + j];
            if v.is_nan() { -1.0 } else { v }
        };
        let mut order: Vec<(usize, usize)> = (0..self.n)
            .map(|j| ((0..self.c).filter(|&i| x(i, j) != x(i, seed)).count(), j))
            .collect();
        order.sort_by_key(|&(k, _)| k); // sort_by_key устойчив, как kind="stable"
        let mut mask = vec![false; self.n];
        mask[seed] = true;
        for &(_, j) in &order {
            if j != seed && allowed[j] {
                mask[j] = true;
                if self.inside(&mask) != Some(false) {
                    mask[j] = false;
                }
            }
        }
        Ok(mask)
    }

    /// `_Vals.inside(mask)` целиком: None — ритуала нет, иначе есть ли отказ внутри.
    fn any_inside(&self, mask: Vec<bool>) -> PyResult<Option<bool>> {
        if mask.len() != self.n {
            return Err(pyo3::exceptions::PyValueError::new_err("mask не по размеру"));
        }
        Ok(self.inside(&mask))
    }
}
