// Numerical core. No browser dependencies. All arrays are row-major.
export type Raster = { width: number; height: number; data: Uint8ClampedArray };
export type Options = {
  cols: number;
  rows: number;
  mesh?: boolean;
  pyramid?: boolean;
  confidence?: boolean;
  uniform?: boolean;
};
type Field = Float64Array;
const zeros = (size: number) => new Float64Array(size);
const clip = (x: number, n: number) => Math.min(n - 1, Math.max(0, x));
const nearest = (x: number) =>
  x - Math.floor(x) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x);
function blur(a: Field, w: number, sy: number, sx = sy, box = false): Field {
  const h = a.length / w;
  for (const vertical of [true, false]) {
    const sigma = vertical ? sy : sx;
    if (!sigma) continue;
    const n = box ? 1 : Math.floor(sigma * 4 + 0.5);
    const weights = Array.from({ length: n * 2 + 1 }, (_, i) =>
      box ? 1 : Math.exp(-0.5 * ((i - n) / sigma) ** 2),
    );
    const total = weights.reduce((a, b) => a + b, 0);
    const out = zeros(a.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let value = 0;
        for (let k = -n; k <= n; k++) {
          const j = vertical ? clip(y + k, h) * w + x : y * w + clip(x + k, w);
          value += a[j] * weights[k + n];
        }
        out[y * w + x] = value / total;
      }
    a = out;
  }
  return a;
}
function interp(a: Field, w: number, y: number, x: number) {
  y = clip(y, a.length / w);
  x = clip(x, w);
  const i = Math.floor(y),
    j = Math.floor(x),
    t = y - i,
    u = x - j;
  const next = Math.min(j + 1, w - 1);
  const row = (r: number) => a[r * w + j] * (1 - u) + a[r * w + next] * u;
  return row(i) * (1 - t) + row(Math.min(i + 1, a.length / w - 1)) * t;
}
function profiles(im: Raster, vertical: boolean, strips: number) {
  const { width: w, height: h, data: a } = im;
  const length = vertical ? w : h,
    other = vertical ? h : w,
    stride = length + 1;
  const out = zeros(stride * strips);
  for (let s = 0; s < strips; s++) {
    const lo = nearest((s * other) / strips),
      hi = nearest(((s + 1) * other) / strips);
    for (let j = lo; j < hi; j++)
      for (let x = 1; x < length; x++) {
        const p = (vertical ? j * w + x : x * w + j) * 4,
          q = p - (vertical ? 4 : 4 * w);
        let e = Math.abs(a[p + 3] - a[q + 3]);
        for (let c = 0; c < 3; c++)
          e = Math.max(
            e,
            Math.abs(a[p + c] * a[p + 3] - a[q + c] * a[q + 3]) / 255,
          );
        out[s * stride + x] += Math.max(0, Math.min(60, e - 8)) / (hi - lo);
      }
  }
  return out;
}
// A compact global period estimate for the upload form. The Python tool also
// has a strip-spectrum fallback. Users can override both dimensions here.
export function detect(im: Raster): [number, number] {
  function axis(horizontal: boolean) {
    const a = profiles(im, horizontal, 1),
      n = a.length - 1,
      total = a.reduce((v, t) => v + t, 0);
    let best = 0,
      at = 0;
    for (let k = 4; k <= Math.min(256, n / 3); k++) {
      let re = 0,
        imag = 0;
      for (let i = 1; i < n; i++) {
        const t = (i * 2 * Math.PI * k) / n;
        re += a[i] * Math.cos(t);
        imag += a[i] * Math.sin(t);
      }
      const score = Math.hypot(re, imag) / Math.max(total, 1) / k ** 0.1;
      if (score > best) {
        best = score;
        at = k;
      }
    }
    return best > 0.115 ? at : 0;
  }
  return [axis(true), axis(false)];
}
function fit(
  im: Raster,
  vertical: boolean,
  count: number,
  strips: number,
  uniform: boolean,
): Field {
  const len = vertical ? im.width : im.height,
    p = len / count,
    step = len + 1,
    W = count + 1;
  const path = zeros(strips * W);
  if (uniform) {
    for (let i = 0; i < path.length; i++) path[i] = (i % W) * p;
    return path;
  }
  const e = blur(
    profiles(im, vertical, strips),
    step,
    0.65,
    Math.max(0.55, p / 16),
  );
  for (let i = 0; i < e.length; i++) e[i] /= e[i] + 5;
  const r = Math.max(2, Math.ceil(Math.min(p * 2.25, 64))),
    n = r * 2 + 1;
  const min = Math.ceil(0.55 * p),
    max = Math.floor(1.5 * p);
  const penalty = Array.from(
    { length: max + 1 },
    (_, i) => 6 * (i / p - 1) ** 2,
  );
  // Restrict the predecessor loop to legal cell widths.
  function solve(prior?: Field) {
    const back = new Uint8Array(W * n);
    let prev = zeros(n),
      next = zeros(n);
    for (let s = 0; s < strips; s++) {
      prev.fill(Infinity);
      prev[r] = 0;
      for (let i = 1; i <= count; i++) {
        const center = nearest(i * p),
          gap = center - nearest((i - 1) * p);
        for (let j = 0; j < n; j++) {
          const x = center + j - r;
          if (x < 0 || x > len) {
            next[j] = Infinity;
            continue;
          }
          let best = Infinity,
            id = 0;
          for (
            let u = Math.max(0, j + gap - max);
            u <= Math.min(n - 1, j + gap - min);
            u++
          ) {
            const cost = prev[u] + penalty[gap + j - u];
            if (cost < best) {
              best = cost;
              id = u;
            }
          }
          back[i * n + j] = id;
          next[j] =
            best +
            0.002 * ((x - i * p) / p) ** 2 -
            e[s * step + x] +
            (prior ? 1.15 * ((x - prior[s * W + i]) / p) ** 2 : 0);
        }
        const swap = prev;
        prev = next;
        next = swap;
      }
      let state = r;
      for (let i = count; i > 0; i--) {
        path[s * W + i] = nearest(i * p) + state - r;
        state = back[i * n + state];
      }
    }
  }
  solve();
  solve(blur(path, W, 1.4, 0));
  return blur(path, W, 0.55, 0);
}

type Pair = [Field, Field];
function pyramid(raw: Field, w: number, h: number): Field {
  let prev = zeros(0),
    pw = 0;
  for (const scale of [4, 2, 1]) {
    const level = blur(raw, w, 0.45 * scale);
    const nx = Math.ceil(w / scale),
      ny = Math.ceil(h / scale),
      z = zeros(nx * ny);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const v = level[(j * w + i) * scale];
        z[j * nx + i] =
          v - (pw ? nearest(v - interp(prev, pw, j / 2, i / 2)) : 0);
      }
    prev = z;
    pw = nx;
  }
  return prev;
}
function mesh(d: Pair, w: number): Pair {
  let x = blur(d[0], w, 1),
    y = blur(d[1], w, 1);
  for (let t = 0; t < 12; t++) {
    const u = blur(x, w, 1, 1, true),
      v = blur(y, w, 1, 1, true);
    for (let i = 0; i < x.length; i++) {
      const k =
        0.38 / (1 + ((x[i] - d[0][i]) ** 2 + (y[i] - d[1][i]) ** 2) / 0.055);
      x[i] = (u[i] + k * d[0][i]) / (1 + k);
      y[i] = (v[i] + k * d[1][i]) / (1 + k);
    }
  }
  return [x, y];
}
function risk(im: Raster, w: number, h: number, raw: Pair, d: Pair): Field {
  const u = blur(raw[0], w, 1.25),
    v = blur(raw[1], w, 1.25),
    out = zeros(w * h);
  for (let i = 0; i < out.length; i++) {
    const x = (i % w) + 0.5 + d[0][i],
      y = Math.floor(i / w) + 0.5 + d[1][i];
    let spread = 0;
    for (let c = 0; c < 4; c++) {
      let lo = 255,
        hi = 0;
      for (const dx of [-0.32, 0.32])
        for (const dy of [-0.32, 0.32]) {
          const a = clip(Math.floor(((x + dx) * im.width) / w), im.width),
            b = clip(Math.floor(((y + dy) * im.height) / h), im.height);
          const z = im.data[(b * im.width + a) * 4 + c];
          lo = Math.min(z, lo);
          hi = Math.max(z, hi);
        }
      spread = Math.max(spread, hi - lo);
    }
    const rough = Math.hypot(raw[0][i] - u[i], raw[1][i] - v[i]);
    const disagreement = Math.hypot(raw[0][i] - d[0][i], raw[1][i] - d[1][i]);
    out[i] =
      1 -
      Math.exp(
        -1.3 * Math.min(1, spread / 40) - 3 * rough - 1.5 * disagreement,
      );
  }
  return out;
}
function correct(d: Field, s: Field, w: number) {
  const k = s.map((v) => (1 - v) ** 2 + 0.03),
    m = blur(k, w, 1.3),
    a = blur(
      d.map((v, i) => v * k[i]),
      w,
      1.3,
    );
  return d.map((v, i) => v + (a[i] / m[i] - v) * s[i] ** 2);
}
function adjust(
  lines: Field,
  delta: Field,
  n: number,
  strips: number,
  p: number,
  horizontal: boolean,
) {
  for (let s = 0; s < strips; s++) {
    let last = 0;
    for (let i = 1; i < n; i++) {
      const j = s * (n + 1) + i,
        a = horizontal ? s * n + i : i * strips + s,
        b = a - (horizontal ? 1 : strips);
      last = Math.max(
        last,
        Math.min(
          0.75 * n * p,
          lines[j] + (delta[a] + delta[b]) * 0.5 * p - 0.25 * i * p,
        ),
      );
      lines[j] = last + 0.25 * i * p;
    }
  }
}
function read(im: Raster, x: Field, y: Field, w: number, h: number): Raster {
  const out = new Uint8ClampedArray(w * h * 4);
  const buf = new Uint8Array(16),
    offsets = [-0.24, -0.08, 0.08, 0.24];
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++) {
      const y0 = interp(y, h + 1, i, j + 0.5);
      const row = (y0 * h) / im.height - 0.5;
      const left = interp(x, w + 1, row, i),
        right = interp(x, w + 1, row, i + 1);
      const xc = (left + right) / 2;
      const col = (xc * w) / im.width - 0.5;
      const top = interp(y, h + 1, col, j),
        btm = interp(y, h + 1, col, j + 1);
      const yc = (top + btm) / 2,
        k = (j * w + i) * 4;
      for (let c = 0; c < 4; c++) {
        let index = 0;
        for (const fy of offsets)
          for (const fx of offsets) {
            const a = clip(Math.floor(xc + fx * (right - left)), im.width),
              b = clip(Math.floor(yc + fy * (btm - top)), im.height);
            buf[index++] = im.data[(b * im.width + a) * 4 + c];
          }
        buf.sort();
        out[k + c] = (buf[7] + buf[8]) >> 1;
      }
      if (out[k + 3] < 128) out.fill(0, k, k + 4);
      else out[k + 3] = 255;
    }
  return { data: out, width: w, height: h };
}
export function prepare(im: Raster, opt: Options) {
  const { cols: w, rows: h } = opt;
  if (
    !Number.isInteger(w) ||
    !Number.isInteger(h) ||
    Math.min(w, h) < 2 ||
    Math.max(w, h) > 256 ||
    2 * w > im.width ||
    2 * h > im.height
  )
    throw Error(
      "Задайте от 2 до 256 ячеек по каждой оси. Минимум 2 пикселя на ячейку.",
    );
  const x = fit(im, true, w, h, !!opt.uniform),
    y = fit(im, false, h, w, !!opt.uniform);
  const raw: Pair = [zeros(w * h), zeros(w * h)];
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++) {
      const a = j * (w + 1) + i,
        b = i * (h + 1) + j;
      raw[0][j * w + i] = (0.5 * (x[a] + x[a + 1]) * w) / im.width - i - 0.5;
      raw[1][j * w + i] = (0.5 * (y[b] + y[b + 1]) * h) / im.height - j - 0.5;
    }
  return (flags: Partial<Options>) => {
    const settings = { ...opt, ...flags };
    let d: Pair =
      settings.pyramid && !opt.uniform
        ? [pyramid(raw[0], w, h), pyramid(raw[1], w, h)]
        : raw;
    if (settings.mesh && !opt.uniform) d = mesh(d, w);
    const scores = risk(im, w, h, raw, d);
    if (settings.confidence && !opt.uniform)
      d = [correct(d[0], scores, w), correct(d[1], scores, w)];
    const lx = x.slice(),
      ly = y.slice();
    if (d !== raw) {
      adjust(
        lx,
        d[0].map((v, i) => v - raw[0][i]),
        w,
        h,
        im.width / w,
        true,
      );
      adjust(
        ly,
        d[1].map((v, i) => v - raw[1][i]),
        h,
        w,
        im.height / h,
        false,
      );
    }
    return { image: read(im, lx, ly, w, h), scores };
  };
}
export function recover(im: Raster, opt: Options) {
  return prepare(im, opt)(opt);
}
