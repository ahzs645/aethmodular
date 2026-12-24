// One worker owns one instance, fits one seed and releases all memory when terminated.
const seq = (n) => Array.from({ length: n }, (_, i) => i);
const total = (xs) => xs.reduce((a, b) => a + b, 0);
const array = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
const indices = seq(5);
function permutations(v) {
  return v.length
    ? v.flatMap((x, i) => permutations(v.filter((y) => x !== y)).map((a) => [x, ...a]))
    : [[]];
}
const orders = permutations(indices);
function leastSquares(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let k = i;
    for (let j = i + 1; j < n; j++) if (Math.abs(M[j][i]) > Math.abs(M[k][i])) k = j;
    [M[i], M[k]] = [M[k], M[i]];
    let d = M[i][i];
    if (!Number.isFinite(d) || Math.abs(d) < 1e-16) return null;
    for (let j = i; j <= n; j++) M[i][j] /= d;
    for (let j = 0; j < n; j++)
      if (j !== i) {
        const p = M[j][i];
        for (let k = i; k <= n; k++) M[j][k] -= p * M[i][k];
      }
  }
  return M.map((r) => r[n]);
}
// At five factors there are just 31 nonempty active sets. Check all feasible faces.
function nnls(g, b) {
  const dot = (i, j) => total(g.map((r, t) => r[i] * (j === 5 ? b[t] : r[j])));
  const lhs = indices.map((i) => indices.map((j) => dot(i, j))),
    rhs = indices.map((i) => dot(i, 5));
  let best = Array(5).fill(0),
    error = total(b.map((x) => x * x));
  for (let bits = 31; bits > 0; bits--) {
    const I = indices.filter((i) => bits & (1 << i));
    const x = leastSquares(
      I.map((i) => I.map((j) => lhs[i][j])),
      I.map((i) => rhs[i]),
    );
    if (!x || x.some((v) => v < 0 || !Number.isFinite(v))) continue;
    const z = best.map(() => 0);
    I.forEach((i, k) => (z[i] = x[k]));
    const e = total(g.map((r, t) => (total(r.map((v, i) => v * z[i])) - b[t]) ** 2));
    if (e < error) {
      best = z;
      error = e;
    }
    if (bits === 31) break;
  }
  return best;
}
function score({ F, K, V }, G, H, n, m) {
  const cosine = indices.map((i) =>
    indices.map((k) => {
      let a = 0,
        b = 0,
        c = 0;
      for (let j = 0; j < m; j++) {
        const f = F[i * m + j],
          h = H[j * 5 + k];
        a += f * h;
        b += f * f;
        c += h * h;
      }
      return a / Math.sqrt(b * c) || 0;
    }),
  );
  let max = -1,
    perm;
  for (const p of orders) {
    const s = total(p.map((j, i) => cosine[i][j]));
    if (s > max) {
      max = s;
      perm = p;
    }
  }
  const g = array(n, (i) => perm.map((k) => G[i * 5 + k]));
  const c = nnls(
    g,
    array(n, (i) => total(K.slice(5 * i, 5 * i + 5)) * V[i]),
  );
  const mass = g.map((r, i) => r.map((v, k) => (v * c[k]) / V[i]));
  let den = 0,
    num = 0;
  const sum = indices.map((k) => total(mass.map((r) => r[k])));
  const r = indices.map((k) => {
    let cm = 0,
      cv = 0,
      kmean = 0,
      kv = 0;
    for (let i = 0; i < n; i++) kmean += K[i * 5 + k] / n;
    mass.forEach((row, i) => {
      let x = row[k] - sum[k] / n,
        y = K[i * 5 + k] - kmean;
      cm += x * y;
      cv += x * x;
      kv += y * y;
      den += K[i * 5 + k] ** 2;
      num += (row[k] - K[i * 5 + k]) ** 2;
    });
    return cm / Math.sqrt(cv * kv) || 0;
  });
  return {
    misfit: Math.sqrt(num / den),
    min_r: Math.min(...r),
    min_cos: Math.min(...perm.map((j, i) => cosine[i][j])),
    shares: sum.map((x) => (100 * x) / total(sum)),
  };
}
self.onmessage = async ({ data: d }) => {
  try {
    const { wasm, X, U, init, seed, method } = d;
    const t0 = performance.now();
    const {
      instance: { exports: api },
    } = await WebAssembly.instantiate(wasm);
    const n = 101,
      m = U.length;
    const G = api.buffer(n * 30),
      H = api.buffer(m * 30),
      info = api.buffer(8),
      x = api.buffer(n * m),
      u = api.buffer(m);
    const mem = (ptr, len) => new Float64Array(api.memory.buffer, ptr, len);
    mem(x, n * m).set(X);
    mem(u, m).set(U);
    const means = array(m, (j) => {
      let s = 0;
      for (let i = 0; i < n; i++) s += Math.max(0, X[i * m + j]);
      return s / n / U[j];
    });
    const floor = Math.max(total(means) / m, Number.EPSILON) * 0.01;
    const h = mem(H, m * 5);
    for (let j = 0; j < m; j++)
      for (let k = 0; k < 5; k++)
        h[j * 5 + k] = ((init[k * m + j] * Math.max(means[j], floor)) / 5) * U[j];
    mem(G, n * 5).set(init.subarray(m * 5));
    const limit = { standard: 0, robust_wide: 4 * Math.sqrt(12), robust: 4 }[method];
    const err = api.pmf_fit(n, m, x, u, G, H, limit, info);
    if (err) throw Error("Invalid inputs or nonfinite values in PMF.");
    const metrics = mem(info, 8);
    const rows = [0, -0.0005, -0.001, -0.002, -0.003, -0.005].map((push, k) => ({
      method,
      seed,
      push,
      iterations: metrics[0],
      converged: !!metrics[1],
      base_q: metrics[2],
      rise: 100 * (metrics[2 + k] / metrics[2] - 1),
      ...score(d, mem(G + k * n * 40, n * 5), mem(H + k * m * 40, m * 5), n, m),
    }));
    if (rows.some((r) => !Number.isFinite(r.misfit) || r.shares.some((x) => !Number.isFinite(x))))
      throw Error("Invalid PMF scores.");
    self.postMessage({ rows, ms: performance.now() - t0 });
  } catch (e) {
    self.postMessage({ error: e.message });
  }
};
