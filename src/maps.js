// Reading, classifying and decoding image maps.

export const TYPES = ['color', 'depth', 'normals', 'segments', 'background', 'bgdepth'];

export function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not load image'));
    img.src = src;
  });
}

const scratch = document.createElement('canvas');
const sctx = scratch.getContext('2d', { willReadFrequently: true });

// Resample an image to w×h. Data maps use nearest sampling: averaging two
// rainbow depth colours or two segment colours would invent a third value.
export function rasterize(img, w, h, smooth) {
  scratch.width = w; scratch.height = h;
  sctx.imageSmoothingEnabled = smooth;
  sctx.imageSmoothingQuality = 'high';
  sctx.clearRect(0, 0, w, h);
  sctx.drawImage(img, 0, 0, w, h);
  return sctx.getImageData(0, 0, w, h).data;
}

function hsv(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d > 0) {
    if (mx === r) h = ((g - b) / d + 6) % 6;
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
  }
  return [h * 60, mx ? d / mx : 0, mx / 255];
}

function stats(img) {
  const n = 64, d = rasterize(img, n, n, false);
  let black = 0, unit = 0, bright = 0, vivid = 0, satSum = 0;
  const total = n * n;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2];
    const [, s, v] = hsv(r, g, b);
    satSum += s;
    if (v < 0.1) { black++; continue; }
    if (v > 0.93) bright++;
    if (s > 0.8 && v > 0.8) vivid++;
    const x = r / 127.5 - 1, y = g / 127.5 - 1, z = b / 127.5 - 1;
    if (Math.abs(Math.hypot(x, y, z) - 1) < 0.2) unit++;
  }
  const lit = Math.max(1, total - black);
  return { black: black / total, unit: unit / lit, bright: bright / lit, vivid: vivid / lit, sat: satSum / total };
}

// Decide what kind of map an image is, from its file name first and then its pixels.
export function classify(img, name = '') {
  const f = name.toLowerCase();
  if (/background|(^|[^a-z])bg([^a-z]|$)|layer[ _-]?0/.test(f)) return /depth/.test(f) ? 'bgdepth' : 'background';
  if (/depth|disparity/.test(f)) return 'depth';
  if (/normal/.test(f)) return 'normals';
  if (/seg|mask|instance/.test(f)) return 'segments';
  if (/colou?r|rgb|albedo|photo/.test(f)) return 'color';
  const s = stats(img);
  if (s.black > 0.5 || (s.black > 0.15 && s.vivid > 0.5)) return 'segments'; // coloured blobs on black
  if (s.unit > 0.48) return 'normals';              // most pixels decode to unit vectors (photos: ~0.3)
  if (s.bright > 0.75) return 'depth';              // rainbow colours always have a channel at full
  if (s.sat < 0.03) return 'depth';                 // pure grayscale
  return 'color';
}

export function looksRainbow(data) {
  let sat = 0, n = 0;
  for (let i = 0; i < data.length; i += 16) { sat += hsv(data[i], data[i + 1], data[i + 2])[1]; n++; }
  return sat / n > 0.2;
}

// Nano Banana 3 depth encoding, from Google's cookbook
// (quickstarts/Promptable_visual_perception.ipynb, decode_hilbert_depth):
// a pixel's colour walks 7 unit edges of the RGB cube from near to far,
//   black 0 m → red 0.8 → yellow 1.83 → green 3.23 → cyan 5.28 → blue 8.71 → magenta 16.5 → white ∞
// w = distance along that path / 7, and  metres = 10 · ((1 − w)^−½ − 1).
const PATH = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1]];
const OFF_PATH = 0.28;   // max colour distance from the path to still count as depth
const SKY_W = 0.992;     // beyond ~100 m: treat as sky
export const wToMetres = w => 10 * (Math.pow(1 - Math.min(w, 0.9995), -0.5) - 1);
export const metresToW = m => 1 - Math.pow(1 + m / 10, -2);

// Depth decode. Rainbow maps return w per pixel (0 near … 1 infinity); gray
// maps return 0 near … 1 far. NaN = unusable, Infinity = sky.
export function decodeDepth(data, count, encoding) {
  const u = new Float32Array(count);
  const mode = encoding === 'auto' ? (looksRainbow(data) ? 'rainbow' : 'gray-near') : encoding;
  for (let p = 0, i = 0; p < count; p++, i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    if (mode !== 'rainbow') {
      const v = (r + g + b) / 765;
      u[p] = mode === 'gray-near' ? 1 - v : v;
      continue;
    }
    // exact decode: nearest point on the published 7-edge colour path
    const x = r / 255, y = g / 255, z = b / 255;
    let best = Infinity, w = 0;
    for (let k = 0; k < 7; k++) {
      const a0 = PATH[k], a1 = PATH[k + 1];
      const dx = a1[0] - a0[0], dy = a1[1] - a0[1], dz = a1[2] - a0[2];
      let t = (x - a0[0]) * dx + (y - a0[1]) * dy + (z - a0[2]) * dz; // edges have unit length
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const ex = x - a0[0] - t * dx, ey = y - a0[1] - t * dy, ez = z - a0[2] - t * dz;
      const d2 = ex * ex + ey * ey + ez * ez;
      if (d2 < best) { best = d2; w = (k + t) / 7; }
    }
    // far off the path = not a depth colour (a blend across an edge, or leftover texture)
    u[p] = best > OFF_PATH * OFF_PATH ? NaN : w >= SKY_W ? Infinity : w;
  }
  return { u, mode };
}

// Edge-preserving smoothing: removes 8-bit banding without blurring across depth steps.
export function smoothDepth(u, w, h, passes) {
  let a = u, b = new Float32Array(u.length);
  const sigma = 0.008; // in w units: small enough not to bridge a real depth step
  for (let k = 0; k < passes; k++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = y * w + x, c = a[p];
        if (!isFinite(c)) { b[p] = c; continue; }
        let sum = 0, wsum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy; if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx; if (xx < 0 || xx >= w) continue;
            const q = a[yy * w + xx];
            if (!isFinite(q)) continue;
            const d = (q - c) / sigma, wt = Math.exp(-d * d);
            sum += q * wt; wsum += wt;
          }
        }
        b[p] = sum / wsum;
      }
    }
    [a, b] = [b, a];
  }
  return a;
}

// ---- normal-guided refinement ----
// A surface normal fixes how fast log-depth changes from one pixel to the next:
//   d(log z)/dx =  nx / D,   d(log z)/dy = -ny / D,   D = nz·f − nx·x + ny·y
// (camera space: x right, y up, z towards the viewer; pixel y runs down).
// NB3 normal maps encode x pointing LEFT (red = facing left). Measured: with x
// flipped the map's slopes correlate ~0.7 with the depth map, unflipped ~0.
export const NORMAL_X = -1;
export function normalGradients(nor, w, h, f) {
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  const dMin = 0.04 * f;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, i = p * 4;
    let nx = NORMAL_X * (nor[i] / 127.5 - 1), ny = nor[i + 1] / 127.5 - 1, nz = nor[i + 2] / 127.5 - 1;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const D = Math.max(dMin, nz * f - nx * (x + 0.5 - w / 2) + ny * (y + 0.5 - h / 2));
    gx[p] = nx / D; gy[p] = -ny / D;
  }
  return { gx, gy };
}

// Where does the surface really break? An edge is a break when the depth step
// is larger than the normals can explain (or, with no normals, simply large).
export function findBreaks(L, w, h, g, T) {
  const bR = new Uint8Array(w * h), bD = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, a = L[p];
    if (x < w - 1) {
      const d = L[p + 1] - a, e = g ? (g.gx[p] + g.gx[p + 1]) / 2 : 0;
      bR[p] = !(Math.abs(d - e) <= T && Math.abs(d) < 1.2) ? 1 : 0;
    } else bR[p] = 1;
    if (y < h - 1) {
      const d = L[p + w] - a, e = g ? (g.gy[p] + g.gy[p + w]) / 2 : 0;
      bD[p] = !(Math.abs(d - e) <= T && Math.abs(d) < 1.2) ? 1 : 0;
    } else bD[p] = 1;
  }
  return { bR, bD };
}

// Solve for the log-depth whose slopes follow the normals while staying close
// to the depth map (screened Poisson, Gauss–Seidel with over-relaxation).
// Breaks are left alone, so objects keep their silhouettes.
export function refineWithNormals(L0, w, h, g, strength, T) {
  const { bR, bD } = findBreaks(L0, w, h, g, T);
  const L = Float32Array.from(L0);
  const lambda = 0.5 * Math.pow(1 - strength, 3) + 0.004, omega = 1.7, iters = 70;
  for (let k = 0; k < iters; k++) {
    const fwd = (k & 1) === 0;
    for (let yy = 0; yy < h; yy++) {
      const y = fwd ? yy : h - 1 - yy;
      for (let xx = 0; xx < w; xx++) {
        const x = fwd ? xx : w - 1 - xx, p = y * w + x, c = L0[p];
        if (c !== c) continue;
        let sum = lambda * c, ws = lambda;
        if (!bR[p]) { sum += L[p + 1] - (g.gx[p] + g.gx[p + 1]) / 2; ws++; }
        if (x > 0 && !bR[p - 1]) { sum += L[p - 1] + (g.gx[p - 1] + g.gx[p]) / 2; ws++; }
        if (!bD[p]) { sum += L[p + w] - (g.gy[p] + g.gy[p + w]) / 2; ws++; }
        if (y > 0 && !bD[p - w]) { sum += L[p - w] + (g.gy[p - w] + g.gy[p]) / 2; ws++; }
        L[p] += omega * (sum / ws - L[p]);
      }
    }
  }
  return L;
}

// ---- background layer ----
// Fit the separately estimated background depth to the scene depth, find the
// pixels where something stands in front of it, and stitch the two so the
// background passes seamlessly behind every foreground object.
export function fitBackground(L, Lb, col, colB, w, h) {
  const n = w * h;
  let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
  for (let p = 0, i = 0; p < n; p++, i += 4) {
    const a = Lb[p], b = L[p];
    if (a !== a || b !== b) continue;
    if (col && colB && Math.abs(col[i] - colB[i]) + Math.abs(col[i + 1] - colB[i + 1]) + Math.abs(col[i + 2] - colB[i + 2]) > 45) continue;
    sx += a; sy += b; sxx += a * a; sxy += a * b; m++;
  }
  let s = 1, o = 0;
  const den = m * sxx - sx * sx;
  if (m > 50 && Math.abs(den) > 1e-6) { s = (m * sxy - sx * sy) / den; o = (sy - s * sx) / m; }
  if (!(s > 0.3 && s < 3)) { s = 1; o = m ? (sy - sx) / m : 0; }

  const raw = new Uint8Array(n), Lbg = new Float32Array(n), delta = new Float32Array(n);
  for (let p = 0; p < n; p++) {
    const b = s * Lb[p] + o; Lbg[p] = b;
    raw[p] = (b === b) && (L[p] !== L[p] || b - L[p] > 0.10) ? 1 : 0;
  }
  // grow the region a little so blended silhouette pixels are replaced too
  let mask = raw;
  for (let k = 0; k < 3; k++) {
    const next = Uint8Array.from(mask);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = y * w + x;
      if (mask[p] || Lbg[p] !== Lbg[p]) continue;
      if ((x > 0 && mask[p - 1]) || (x < w - 1 && mask[p + 1]) || (y > 0 && mask[p - w]) || (y < h - 1 && mask[p + w])) next[p] = 1;
    }
    mask = next;
  }
  // outside the region the scene depth is the truth; carry its offset inwards
  const inside = [];
  for (let p = 0; p < n; p++) {
    if (mask[p]) inside.push(p);
    else delta[p] = (L[p] === L[p] && Lbg[p] === Lbg[p]) ? L[p] - Lbg[p] : NaN;
  }
  for (let k = 0; k < 250; k++) {
    for (let j = 0; j < inside.length; j++) {
      const p = (k & 1) ? inside[inside.length - 1 - j] : inside[j], x = p % w;
      let sum = 0, c = 0, q;
      if (x > 0 && (q = delta[p - 1]) === q) { sum += q; c++; }
      if (x < w - 1 && (q = delta[p + 1]) === q) { sum += q; c++; }
      if (p >= w && (q = delta[p - w]) === q) { sum += q; c++; }
      if (p < n - w && (q = delta[p + w]) === q) { sum += q; c++; }
      if (c) delta[p] = sum / c;
    }
  }
  for (let p = 0; p < n; p++) {
    if (!mask[p]) { Lbg[p] = L[p]; continue; }
    let v = Lbg[p] + delta[p];
    if (raw[p] && L[p] === L[p] && v < L[p] + 0.05) v = L[p] + 0.05; // stay behind the object
    Lbg[p] = v;
  }
  return { Lbg, raw, mask, covered: inside.length / n };
}

// ---- calibration ----
// NB3's depth is right up to a scale and a shift (Google's benchmarks report it
// "after per-image scale-and-shift alignment"; unaligned metric accuracy is
// much lower). Scale does not change the shape of the scene, but a shift does:
// it stretches or squashes everything along the view direction. Normals fix it.
// Over a smooth run of pixels the normals give the true ratio r of the depths
// at its two ends, so (z1 + c) / (z0 + c) = r, i.e. c = (z1 − r·z0) / (r − 1).
// Take the median c over many runs.
export function estimateShift(L, g, w, h) {
  const B = 16, cs = [];
  for (let y = 2; y < h - B - 1; y += 3) for (let x = 2; x < w - B - 1; x += 3) {
    const p = y * w + x;
    for (let k = 0; k < 2; k++) {
      const st = k ? w : 1;
      let e = 0, ok = true;
      for (let j = 0; j < B; j++) {
        const i0 = p + j * st, i1 = i0 + st;
        if (!(Math.abs(L[i1] - L[i0]) < 0.06)) { ok = false; break; } // stay on one surface
        e += (k ? g.gy[i0] + g.gy[i1] : g.gx[i0] + g.gx[i1]) / 2;
      }
      if (!ok || Math.abs(e) < 0.05) continue; // flat-on surfaces say nothing about the shift
      const z0 = Math.exp(L[p]), z1 = Math.exp(L[p + B * st]);
      if (z0 > 30 || z1 > 30) continue;
      const r = Math.exp(e), c = (z1 - r * z0) / (r - 1);
      if (isFinite(c)) cs.push(c);
    }
  }
  if (cs.length < 300) return null;
  cs.sort((a, b) => a - b);
  const q = f => cs[Math.floor(cs.length * f)];
  return { shift: q(0.5), lo: q(0.25), hi: q(0.75), used: cs.length };
}
