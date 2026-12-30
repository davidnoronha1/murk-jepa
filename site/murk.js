// JavaScript port of src/murkjepa/degrade (presets.py, physics.py, particles.py, lighting.py).
// Images are planar Float32Array RGB in [0, 1], length 3*H*W. Depth is Float32Array H*W in metres.
// The water physics and lighting match the Python reference exactly. Marine snow follows the
// same distributions but uses its own seeded generator, so particle positions differ.

export function rng(seed) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    random: next,
    uniform: (lo, hi) => lo + (hi - lo) * next(),
    poisson(lambda) {
      if (lambda < 30) {
        let k = 0, p = 1; const l = Math.exp(-lambda);
        do { k++; p *= next(); } while (p > l);
        return k - 1;
      }
      const u = Math.max(next(), 1e-12), v = next();
      const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
      return Math.max(0, Math.round(lambda + Math.sqrt(lambda) * z));
    },
  };
}

export function paramsForSeverity(severity, r, heldOut = false) {
  if (severity === 0) {
    return { beta: [0, 0, 0], backscatter: [0, 0, 0], particleDensity: 0, particleSize: 0,
      sigma: 0, falloff: 0, vignette: 0, exposure: 1, wb: [1, 1, 1] };
  }
  const level = severity + r.uniform(-0.12, 0.12);
  const wb = [1 - 0.004 * level, 1, 1 + 0.002 * level];
  if (severity > 5) {
    const extra = level - 5;
    const s = heldOut ? 10 + extra : 5 + 0.25 * extra;
    return {
      beta: [0.155 * s, 0.12 * s, 0.103 * s],
      backscatter: [0.36 + 0.025 * extra, 0.42 + 0.018 * extra, 0.44 + 0.016 * extra],
      particleDensity: 0.0006 + 0.00035 * extra, particleSize: 0.95 + 0.10 * extra,
      sigma: 0.37 + 0.28 * extra, falloff: 0.06 + 0.055 * extra, vignette: 0.035 + 0.025 * extra,
      exposure: 0.92 - 0.17 * extra, wb,
    };
  }
  const s = level + (heldOut ? 5 : 0);
  return {
    beta: [0.155 * s, 0.12 * s, 0.103 * s], backscatter: [0.36, 0.42, 0.44],
    particleDensity: 0.00012 * level, particleSize: 0.45 + 0.10 * level,
    sigma: 0.074 * level, falloff: 0.012 * level, vignette: 0.007 * level,
    exposure: 1 - 0.016 * level, wb,
  };
}

function blur(img, H, W, sigma) {
  const radius = Math.ceil(3 * sigma);
  const w = new Float32Array(2 * radius + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) { w[i + radius] = Math.exp(-0.5 * (i / sigma) ** 2); sum += w[i + radius]; }
  for (let i = 0; i < w.length; i++) w[i] /= sum;
  const tmp = new Float32Array(img.length), out = new Float32Array(img.length);
  const N = H * W;
  for (let c = 0; c < 3; c++) {
    const o = c * N;
    for (let y = 0; y < H; y++) {
      const row = o + y * W;
      for (let x = 0; x < W; x++) {
        let acc = 0;
        for (let k = -radius; k <= radius; k++) {
          const xx = Math.min(W - 1, Math.max(0, x + k));
          acc += w[k + radius] * img[row + xx];
        }
        tmp[row + x] = acc;
      }
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let acc = 0;
        for (let k = -radius; k <= radius; k++) {
          const yy = Math.min(H - 1, Math.max(0, y + k));
          acc += w[k + radius] * tmp[o + yy * W + x];
        }
        out[o + y * W + x] = acc;
      }
    }
  }
  return out;
}

function waterColumn(img, depth, H, W, p) {
  const N = H * W;
  let largest = 0, constant = true;
  const sigma = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    sigma[i] = Math.min(8, depth[i] * p.sigma);
    if (sigma[i] > largest) largest = sigma[i];
  }
  for (let i = 0; i < N; i++) if (sigma[i] !== largest) { constant = false; break; }
  let direct = img;
  if (largest > 0) {
    if (constant) direct = blur(img, H, W, largest);
    else {
      const middle = blur(img, H, W, largest / 2), far = blur(img, H, W, largest);
      direct = new Float32Array(img.length);
      for (let i = 0; i < N; i++) {
        const f = sigma[i] / largest * 2;
        for (let c = 0; c < 3; c++) {
          const j = c * N + i;
          direct[j] = f <= 1 ? img[j] + (middle[j] - img[j]) * f : middle[j] + (far[j] - middle[j]) * (f - 1);
        }
      }
    }
  }
  const out = new Float32Array(img.length);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < N; i++) {
      const t = Math.exp(-p.beta[c] * depth[i]);
      out[c * N + i] = direct[c * N + i] * t + p.backscatter[c] * (1 - t);
    }
  }
  return out;
}

function marineSnow(img, H, W, density, size, r) {
  if (density <= 0 || size <= 0) return img;
  const N = H * W, opacity = new Float32Array(N);
  const count = r.poisson(H * W * density);
  for (let n = 0; n < count; n++) {
    const x = r.uniform(0, W), y = r.uniform(0, H);
    const minor = size * r.uniform(0.6, 1.2);
    const major = minor * (r.random() < 0.2 ? r.uniform(2, 4) : 1);
    const angle = r.uniform(0, Math.PI), cs = Math.cos(angle), sn = Math.sin(angle);
    const radius = Math.ceil(3 * major), peak = r.uniform(0.12, 0.38);
    for (let yy = Math.max(0, (y | 0) - radius); yy < Math.min(H, (y | 0) + radius + 1); yy++) {
      for (let xx = Math.max(0, (x | 0) - radius); xx < Math.min(W, (x | 0) + radius + 1); xx++) {
        const dx = xx - x, dy = yy - y;
        const u = dx * cs + dy * sn, v = dy * cs - dx * sn;
        const blob = peak * Math.exp(-0.5 * ((u / major) ** 2 + (v / minor) ** 2));
        const k = yy * W + xx;
        if (blob > opacity[k]) opacity[k] = blob;
      }
    }
  }
  const out = new Float32Array(img.length);
  for (let c = 0; c < 3; c++) for (let i = 0; i < N; i++) {
    const v = img[c * N + i];
    out[c * N + i] = v + (1 - v) * opacity[i];
  }
  return out;
}

function lighting(img, H, W, p) {
  const N = H * W, out = new Float32Array(img.length);
  for (let yy = 0; yy < H; yy++) {
    const y = (yy + 0.5) * 2 / H - 1;
    for (let xx = 0; xx < W; xx++) {
      const x = (xx + 0.5) * 2 / W - 1;
      const r2 = (y * y + x * x) / 2;
      const shade = Math.max(0, 1 - p.vignette * r2) / (1 + p.falloff * r2) * p.exposure;
      const i = yy * W + xx;
      for (let c = 0; c < 3; c++) out[c * N + i] = Math.min(1, Math.max(0, img[c * N + i] * shade * p.wb[c]));
    }
  }
  return out;
}

export function degrade(img, H, W, params, depth, seed) {
  const d = depth ?? new Float32Array(H * W).fill(3.0);
  let out = waterColumn(img, d, H, W, params);
  out = marineSnow(out, H, W, params.particleDensity, params.particleSize, rng(seed ^ 0x9e3779b9));
  return lighting(out, H, W, params);
}

export function murkView(img, H, W, depth, severity, seed, heldOut = false) {
  if (severity === 0) return img;
  const r = rng(seed);
  return degrade(img, H, W, paramsForSeverity(severity, r, heldOut), depth, seed + 1);
}
