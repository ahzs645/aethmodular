//! Five-factor PMF for the blank-set experiment. No global state.
//! Columns share measurement uncertainty across filters. G and H are nonnegative, X can be signed.
#![allow(clippy::needless_range_loop)]
use std::{
    array::from_fn,
    ops::{Add, Div, Mul, Sub},
    slice,
};
const W: usize = if cfg!(target_feature = "avx512f") {
    8
} else if cfg!(target_feature = "avx2") {
    4
} else {
    2
};
type Row = [f64; 5];
const PUSH: [f64; 5] = [-0.0005, -0.001, -0.002, -0.003, -0.005];
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
struct V([f64; W]);
fn v(a: f64) -> V {
    V([a; W])
}
macro_rules! ops{
    ($trait:ident,$name:ident,$op:tt)=>{
        impl $trait for V {
            type Output=V;
            #[inline(always)] fn $name(self,r:V)->V{V(from_fn(|j| self.0[j] $op r.0[j]))}
        }
    }
}
ops!(Add,add,+);
ops!(Sub,sub,-);
ops!(Mul,mul,*);
ops!(Div,div,/);
impl V {
    #[inline(always)]
    fn madd(self, b: V, c: V) -> V {
        #[cfg(target_feature = "fma")]
        {
            V(from_fn(|i| self.0[i].mul_add(b.0[i], c.0[i])))
        }
        #[cfg(not(target_feature = "fma"))]
        {
            self * b + c
        }
    }
    #[inline(always)]
    fn sum(self) -> f64 {
        self.0.iter().sum()
    }
    #[inline(always)]
    fn abs(self) -> V {
        V(from_fn(|i| self.0[i].abs()))
    }
    #[inline(always)]
    fn above(self, b: f64) -> V {
        V(from_fn(|i| if self.0[i] > b { self.0[i] } else { b }))
    }
    #[inline(always)]
    fn any_large(self, lim: f64) -> bool {
        self.0.iter().fold(false, |s, &r| s | (r > lim))
    }
}
#[derive(Default)]
struct Check {
    q: f64,
    pg: f64,
    rhs: f64,
}
#[inline(always)]
const fn tri(i: usize, j: usize) -> usize {
    if i <= j {
        i * (11 - i) / 2 + j - i
    } else {
        j * (11 - j) / 2 + i - j
    }
}
fn gram(h: &[Row]) -> [V; 15] {
    let mut c = [0.; 15];
    for row in h {
        for k in 0..5 {
            for l in k..5 {
                c[tri(k, l)] += row[k] * row[l];
            }
        }
    }
    c.map(v)
}
#[inline(always)]
fn grad(g: &[V; 5], b: V, c: &[V; 15], k: usize) -> V {
    let mut s = v(0.);
    for l in 0..5 {
        s = c[tri(k, l)].madd(g[l], s);
    }
    b - s
}
#[inline(always)]
fn sweep(g: &mut [V; 5], b: &[V; 5], c: &[V; 15]) {
    let inv: [V; 5] = from_fn(|k| {
        V(from_fn(|i| {
            let x = c[tri(k, k)].0[i];
            if x > 0. {
                1. / x
            } else {
                0.
            }
        }))
    });
    for _ in 0..12 {
        for k in 0..5 {
            g[k] = grad(g, b[k], c, k).madd(inv[k], g[k]).above(0.);
        }
    }
}
// Pack the two matrix orientations once. The final partial vector is zero-padded.
fn pack(n: usize, m: usize, f: impl Fn(usize, usize) -> f64) -> Vec<V> {
    let mut a = Vec::with_capacity(n.div_ceil(W) * m);
    for i in (0..n).step_by(W) {
        for j in 0..m {
            a.push(V(from_fn(|l| if i + l < n { f(i + l, j) } else { 0. })));
        }
    }
    a
}
// With Huber weights the common Gram matrix gets a correction only for downweighted
// cells. The dense feature builds the full weighted Gram for a performance comparison.
fn block<const ROBUST: bool, const CHECK: bool>(
    z: &mut [Row],
    h: &[Row],
    old_h: &[Row],
    a: &[V],
    lim: f64,
) -> Check {
    let sparse = ROBUST && !cfg!(feature = "dense");
    let base = if !ROBUST || sparse {
        gram(h)
    } else {
        [v(0.); 15]
    };
    let mut d = Check::default();
    for (rows, obs) in z.chunks_mut(W).zip(a.chunks_exact(h.len())) {
        let mut g: [V; 5] = from_fn(|k| V(from_fn(|i| rows.get(i).map_or(0., |r| r[k]))));
        let mut b = [v(0.); 5];
        let mut c = base;
        let mut q = v(0.);
        for ((&x, y), old) in obs.iter().zip(h).zip(old_h) {
            let mut wx = x;
            if ROBUST || CHECK {
                let mut pred = v(0.);
                for k in 0..5 {
                    pred = g[k].madd(v(old[k]), pred);
                }
                let r = (x - pred).abs();
                if ROBUST {
                    if !sparse || r.any_large(lim) {
                        let w = v(lim) / r.above(lim);
                        wx = x * w;
                        let dw = if sparse { w - v(1.) } else { w };
                        for k in 0..5 {
                            let wy = dw * v(y[k]);
                            for l in k..5 {
                                let t = tri(k, l);
                                c[t] = wy.madd(v(y[l]), c[t]);
                            }
                        }
                    }
                    if CHECK {
                        let e = (r - v(lim)).above(0.);
                        q = q + (r - e) * (r - e) + v(2. * lim) * e;
                    }
                } else if CHECK {
                    q = r.madd(r, q);
                }
            }
            for k in 0..5 {
                b[k] = wx.madd(v(y[k]), b[k]);
            }
        }
        if CHECK {
            d.q += q.sum();
            for k in 0..5 {
                let delta = grad(&g, b[k], &c, k);
                for j in 0..rows.len() {
                    let y = delta.0[j];
                    if g[k].0[j] > 0. || y > 0. {
                        d.pg += y * y;
                    }
                }
                d.rhs += (b[k] * b[k]).sum();
            }
        } else {
            sweep(&mut g, &b, &c);
            for (i, r) in rows.iter_mut().enumerate() {
                *r = from_fn(|k| g[k].0[i]);
            }
        }
    }
    d
}
struct Model<'a> {
    u: &'a [f64],
    a: Vec<V>,
    at: Vec<V>,
    g: Vec<Row>,
    h: Vec<Row>,
    old_g: Vec<Row>,
    lim: f64,
}
impl Model<'_> {
    fn normalize(&mut self) {
        let mut s = [0.; 5];
        for r in &self.h {
            for k in 0..5 {
                s[k] += r[k] * r[k];
            }
        }
        for scale in &mut s {
            *scale = if *scale > 0. { scale.sqrt() } else { 1. };
        }
        for r in &mut self.h {
            for k in 0..5 {
                r[k] /= s[k];
            }
        }
        for r in &mut self.g {
            for k in 0..5 {
                r[k] *= s[k];
            }
        }
    }
    fn sort(&mut self) {
        let mut gs = [0.; 5];
        let mut hs = [0.; 5];
        for r in &self.g {
            for k in 0..5 {
                gs[k] += r[k];
            }
        }
        for (r, u) in self.h.iter().zip(self.u) {
            for k in 0..5 {
                hs[k] += r[k] * u;
            }
        }
        let mut order = [0, 1, 2, 3, 4];
        order.sort_by(|&i, &j| (gs[j] * hs[j]).total_cmp(&(gs[i] * hs[i])));
        if order != [0, 1, 2, 3, 4] {
            for row in self.g.iter_mut().chain(&mut self.h) {
                *row = from_fn(|k| row[order[k]]);
            }
        }
    }
    fn rotate(&mut self, p: f64) {
        let mut s = [0.; 5];
        for r in &self.g {
            for k in 0..5 {
                s[k] += r[k];
            }
        }
        for x in &mut s {
            *x = if *x > 0. {
                *x / self.g.len() as f64
            } else {
                1.
            };
        }
        for r in &mut self.g {
            for k in 0..5 {
                r[k] /= s[k];
            }
            let sum = r.iter().sum::<f64>();
            for x in r {
                *x = ((*x) * (1. - p) + p * sum).max(1e-9);
            }
        }
        // T = (1-p)I + p 11'. Invert analytically, then apply the physical-unit floor.
        for (r, u) in self.h.iter_mut().zip(self.u) {
            for k in 0..5 {
                r[k] *= s[k];
            }
            let sub = p * r.iter().sum::<f64>() / (1. + 4. * p);
            for x in r {
                *x = (((*x) - sub) / (1. - p)).max(1e-12 / u);
            }
        }
    }
    fn fit<const ROBUST: bool>(&mut self, steps: usize, save: bool) -> (usize, bool, f64) {
        let mut prev = 0.;
        let mut stable = 0;
        for it in 0..=steps {
            if (steps > 4 && it % 10 == 0) || it == steps {
                if !save && it == steps {
                    return (it, false, 0.);
                }
                let d = block::<ROBUST, true>(&mut self.g, &self.h, &self.h, &self.at, self.lim);
                if it > 0 {
                    let drop = (prev - d.q) / prev;
                    stable = if (-1e-10..1e-7).contains(&drop) {
                        stable + 1
                    } else {
                        0
                    };
                    if stable >= 3 {
                        let e =
                            block::<ROBUST, true>(&mut self.h, &self.g, &self.g, &self.a, self.lim);
                        if d.pg + e.pg <= 1e-10 * (d.rhs + e.rhs) {
                            return (it, true, d.q);
                        }
                    }
                }
                prev = d.q;
                if it == steps {
                    return (it, false, d.q);
                }
            }
            if ROBUST {
                self.old_g.copy_from_slice(&self.g);
            }
            block::<ROBUST, false>(&mut self.g, &self.h, &self.h, &self.at, self.lim);
            block::<ROBUST, false>(&mut self.h, &self.g, &self.old_g, &self.a, self.lim);
            self.normalize();
        }
        unreachable!()
    }
}
/// Execute one start. G and H hold the starting matrices followed by five empty
/// rotation slots. They receive all six states, with H in physical units.
pub fn solve(
    x: &[f64],
    u: &[f64],
    g: &mut [Row],
    h: &mut [Row],
    lim: f64,
) -> Result<[f64; 8], &'static str> {
    let m = u.len();
    if m == 0 || x.is_empty() || !x.len().is_multiple_of(m) {
        return Err("invalid input dimensions");
    }
    let n = x.len() / m;
    if g.len() != 6 * n
        || h.len() != 6 * m
        || !lim.is_finite()
        || lim < 0.
        || u.iter().any(|v| !v.is_finite() || *v <= 0.)
        || x.iter().any(|v| !v.is_finite())
        || g[..n]
            .iter()
            .chain(&h[..m])
            .flatten()
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid inputs");
    }
    let mut model = Model {
        u,
        lim,
        g: g[..n].to_vec(),
        h: h[..m].to_vec(),
        old_g: vec![[0.; 5]; n],
        at: pack(n, m, |i, j| x[i * m + j] / u[j]),
        a: pack(m, n, |j, i| x[i * m + j] / u[j]),
    };
    for (r, v) in model.h.iter_mut().zip(u) {
        for x in r {
            *x /= v;
        }
    }
    let mut info = [0.; 8];
    for turn in 0..6 {
        let rounds = if turn == 0 { 1 } else { 60 };
        let steps = if turn == 0 { 10000 } else { 4 };
        for j in 0..rounds {
            if turn > 0 {
                model.rotate(PUSH[turn - 1]);
            }
            let last = j + 1 == rounds;
            let (it, ok, q) = if lim > 0. {
                model.fit::<true>(steps, last)
            } else {
                model.fit::<false>(steps, last)
            };
            if !q.is_finite() {
                return Err("nonfinite objective");
            }
            model.sort();
            if turn == 0 {
                info[0] = it as f64;
                info[1] = u8::from(ok) as f64;
            }
            info[2 + turn] = q;
        }
        g[turn * n..(turn + 1) * n].copy_from_slice(&model.g);
        for j in 0..m {
            h[turn * m + j] = from_fn(|k| model.h[j][k] * u[j]);
        }
    }
    Ok(info)
}
/// # Safety
/// Buffers must be separate, aligned and valid for n*m, m, 30*n, 30*m, and 8
/// doubles, respectively. X, U and the initial factors must be initialized.
#[no_mangle]
pub unsafe extern "C" fn pmf_fit(
    n: usize,
    m: usize,
    x: *const f64,
    u: *const f64,
    g: *mut Row,
    h: *mut Row,
    lim: f64,
    info: *mut f64,
) -> i32 {
    if n == 0
        || m == 0
        || n > 4096
        || m > 16384
        || x.is_null()
        || u.is_null()
        || g.is_null()
        || h.is_null()
        || info.is_null()
    {
        return 1;
    }
    match solve(
        slice::from_raw_parts(x, n * m),
        slice::from_raw_parts(u, m),
        slice::from_raw_parts_mut(g, 6 * n),
        slice::from_raw_parts_mut(h, 6 * m),
        lim,
    ) {
        Ok(z) => {
            slice::from_raw_parts_mut(info, 8).copy_from_slice(&z);
            0
        }
        Err(_) => 2,
    }
}
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn buffer(n: usize) -> *mut f64 {
    Box::leak(vec![0.; n].into_boxed_slice()).as_mut_ptr()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bad_shapes_and_weights() {
        let mut g = [[1.; 5]; 6];
        let mut h = [[1.; 5]; 12];
        assert!(solve(&[1., 2.], &[1., 0.], &mut g, &mut h, 4.).is_err());
        assert!(solve(&[1., 2.], &[1., f64::NAN], &mut g, &mut h, 4.).is_err());
        assert!(solve(&[1.], &[1., 2.], &mut g, &mut h, 4.).is_err());
    }
    #[test]
    fn signed_odd_dimensions() {
        let (n, m) = (11, 17);
        let x: Vec<_> = (0..n * m)
            .map(|i| ((i * 73 % 127) as f64 - 20.) / 99.)
            .collect();
        let u: Vec<_> = (0..m).map(|i| 0.03 + i as f64 / 300.).collect();
        for lim in [0., 4., 4. * 12_f64.sqrt()] {
            let mut g = vec![[1.; 5]; 6 * n];
            let mut h = vec![[1.; 5]; 6 * m];
            for i in 0..n {
                g[i] = from_fn(|k| 0.5 + ((13 * i + 7 * k) % 19) as f64 / 20.);
            }
            for j in 0..m {
                h[j] = from_fn(|k| 0.1 + ((7 * j + 3 * k) % 29) as f64 / 90.);
            }
            let info = solve(&x, &u, &mut g, &mut h, lim).unwrap();
            assert!(g
                .iter()
                .chain(&h)
                .flatten()
                .all(|x| *x >= 0. && x.is_finite()));
            for t in 0..6 {
                let mut q = 0.;
                for i in 0..n {
                    for j in 0..m {
                        let pred: f64 = (0..5).map(|k| g[t * n + i][k] * h[t * m + j][k]).sum();
                        let r = ((x[i * m + j] - pred) / u[j]).abs();
                        q += if lim > 0. && r > lim {
                            lim * (2. * r - lim)
                        } else {
                            r * r
                        };
                    }
                }
                assert!((info[2 + t] - q).abs() < 1e-8 * q);
            }
        }
    }
}
