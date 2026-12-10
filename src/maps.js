// 图像贴图的读取、自动分类与解码。

export const TYPES = ['color', 'depth', 'normals', 'segments', 'background', 'bgdepth'];

export function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('无法加载图片'));
    img.src = src;
  });
}

const scratch = document.createElement('canvas');
const sctx = scratch.getContext('2d', { willReadFrequently: true });

// 将图像重采样至 w×h。数据贴图使用最近邻采样：若对两个彩虹深度颜色或
// 两个分割颜色取平均，会凭空产生错误的第三种数值。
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

// 判断图像属于哪种贴图：优先匹配文件名，其次分析像素特征。
export function classify(img, name = '') {
  const f = name.toLowerCase();
  if (/background|(^|[^a-z])bg([^a-z]|$)|layer[ _-]?0/.test(f)) return /depth/.test(f) ? 'bgdepth' : 'background';
  if (/depth|disparity/.test(f)) return 'depth';
  if (/normal/.test(f)) return 'normals';
  if (/seg|mask|instance/.test(f)) return 'segments';
  if (/colou?r|rgb|albedo|photo/.test(f)) return 'color';
  const s = stats(img);
  if (s.black > 0.5 || (s.black > 0.15 && s.vivid > 0.5)) return 'segments'; // 黑底上的高饱和色块
  if (s.unit > 0.48) return 'normals';              // 大多数像素可解码为单位向量（普通照片约 0.3）
  if (s.bright > 0.75) return 'depth';              // 彩虹深度图总有至少一个通道接近满值
  if (s.sat < 0.03) return 'depth';                 // 纯灰度图
  return 'color';
}

export function looksRainbow(data) {
  let sat = 0, n = 0;
  for (let i = 0; i < data.length; i += 16) { sat += hsv(data[i], data[i + 1], data[i + 2])[1]; n++; }
  return sat / n > 0.2;
}

// Nano Banana 3 深度编码，源自 Google 官方 Cookbook
// (quickstarts/Promptable_visual_perception.ipynb, decode_hilbert_depth)：
// 像素颜色从近到远依次走过 RGB 立方体的 7 条单位棱：
//   黑 0 m → 红 0.8 → 黄 1.83 → 绿 3.23 → 青 5.28 → 蓝 8.71 → 品红 16.5 → 白 ∞
// w = 沿该路径的距离 / 7，且 metres = 10 · ((1 − w)^−½ − 1)。
const PATH = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1]];
const OFF_PATH = 0.28;   // 距离色彩路径的最大容差，超出则不视为有效深度
const SKY_W = 0.992;     // 超过约 100 m 视为天空
export const wToMetres = w => 10 * (Math.pow(1 - Math.min(w, 0.9995), -0.5) - 1);
export const metresToW = m => 1 - Math.pow(1 + m / 10, -2);

// 深度解码。彩虹图返回每个像素的 w（0 近 … 1 无穷远）；灰度图返回 0 近 … 1 远。
// NaN 表示无效像素，Infinity 表示天空。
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
    // 精确解码：投影到公开的 7 段色彩路径上最近的点
    const x = r / 255, y = g / 255, z = b / 255;
    let best = Infinity, w = 0;
    for (let k = 0; k < 7; k++) {
      const a0 = PATH[k], a1 = PATH[k + 1];
      const dx = a1[0] - a0[0], dy = a1[1] - a0[1], dz = a1[2] - a0[2];
      let t = (x - a0[0]) * dx + (y - a0[1]) * dy + (z - a0[2]) * dz; // 每条棱长度均为单位 1
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const ex = x - a0[0] - t * dx, ey = y - a0[1] - t * dy, ez = z - a0[2] - t * dz;
      const d2 = ex * ex + ey * ey + ez * ez;
      if (d2 < best) { best = d2; w = (k + t) / 7; }
    }
    // 偏离路径过远 = 非深度颜色（边缘混色或残留纹理）
    u[p] = best > OFF_PATH * OFF_PATH ? NaN : w >= SKY_W ? Infinity : w;
  }
  return { u, mode };
}

// 保边平滑：消除 8 位量化色带，同时不会模糊跨越真实深度跳变的边缘。
export function smoothDepth(u, w, h, passes) {
  let a = u, b = new Float32Array(u.length);
  const sigma = 0.008; // 以 w 为单位：足够小，不会跨越真实的深度阶跃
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

// ---- 法线引导细化 ----
// 表面法线决定了相邻像素之间对数深度的变化率：
//   d(log z)/dx =  nx / D,   d(log z)/dy = -ny / D,   D = nz·f − nx·x + ny·y
// （相机坐标系：x 向右，y 向上，z 朝向观察者；像素坐标 y 向下递增）。
// NB3 法线图的 x 轴编码指向左侧（红色 = 朝左）。实测：将 x 取反后，
// 法线图斜率与深度图的相关性约 0.7，未取反则接近 0。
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

// 表面究竟在哪里断开？当深度阶跃超出法线所能解释的范围（或无法线时单纯过大），即判定为断层。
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

// 求解对数深度，使其斜率遵循法线方向，同时贴近原始深度图
// （带筛选的泊松方程，采用超松弛 Gauss-Seidel 迭代）。
// 断层处保持断开，从而保留物体的清晰轮廓。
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

// ---- 背景层拟合 ----
// 将单独估计的背景深度拟合到主场景深度，找出被前景遮挡的像素区域，
// 并将两层无缝拼接，使背景自然地从所有前景物体后方穿过。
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
  // 适度向外膨胀遮罩区域，将边缘混色像素也一并替换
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
  // 区域外部以主场景深度为准；将其偏移量向内平滑插值传递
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
    if (raw[p] && L[p] === L[p] && v < L[p] + 0.05) v = L[p] + 0.05; // 确保背景始终位于前景物体后方
    Lbg[p] = v;
  }
  return { Lbg, raw, mask, covered: inside.length / n };
}

// ---- 深度偏移校准 ----
// NB3 的深度只在尺度与偏移量上正确（Google 基准测试在「逐图尺度与偏移对齐后」
// 评测，未对齐的绝对精度低得多）。尺度不改变场景形状，但偏移量会沿视线方向
// 拉伸或压缩整个场景。法线可以修正这一点：在连续平滑的像素段上，法线给出两端
// 深度的真实比值 r，即 (z1 + c) / (z0 + c) = r，故 c = (z1 − r·z0) / (r − 1)。
// 取大量像素段的中位数 c 即可。
export function estimateShift(L, g, w, h) {
  const B = 16, cs = [];
  for (let y = 2; y < h - B - 1; y += 3) for (let x = 2; x < w - B - 1; x += 3) {
    const p = y * w + x;
    for (let k = 0; k < 2; k++) {
      const st = k ? w : 1;
      let e = 0, ok = true;
      for (let j = 0; j < B; j++) {
        const i0 = p + j * st, i1 = i0 + st;
        if (!(Math.abs(L[i1] - L[i0]) < 0.06)) { ok = false; break; } // 保持在同一连续表面上
        e += (k ? g.gy[i0] + g.gy[i1] : g.gx[i0] + g.gx[i1]) / 2;
      }
      if (!ok || Math.abs(e) < 0.05) continue; // 正对相机的平坦表面无法提供偏移信息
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
