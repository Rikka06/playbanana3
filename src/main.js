import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { createBalls } from './balls.js';
import { createPaint } from './paint.js';
import { TYPES, loadImage, rasterize, classify, decodeDepth, smoothDepth, normalGradients, findBreaks, refineWithNormals, fitBackground, NORMAL_X, wToMetres, metresToW, estimateShift } from './maps.js';

const $ = id => document.getElementById(id);
const SAMPLES = {
  'Kyoto alley': 'alley', 'Library': 'library', 'Greenhouse': 'greenhouse', 'Spaceship': 'spaceship',
  'Souk': 'souk', 'Attic studio': 'attic',
  'Ice cave': 'icecave', 'Wine cellar': 'cellar', 'Yurt': 'yurt', 'Observatory': 'observatory', 'Round cottage': 'cottage', 'Basketball room': 'court',
};
const LABEL = { color: 'Color', depth: 'Depth', normals: 'Normals', segments: 'Segments',
  background: 'Background', bgdepth: 'Background depth' };

// ---------- state ----------
const maps = { color: null, depth: null, normals: null, segments: null, background: null, bgdepth: null }; // {img, url}
const P = {
  mode: 0, surface: 'mesh', detail: 1024, psize: 1.6, isolate: false, sway: true,
  encoding: 'auto', range: 25, curve: 'log', fov: 60, edge: 0.08, smooth: 2, sky: 'backdrop',
  dark: 0, relight: 0, langle: 40, sun: 1, shadow: 0.7, spec: 0.35, refine: 0.7, showFg: true, shiftFix: true,
};

// ---------- three ----------
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x0d0f12);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 5000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.zoomToCursor = true;

const uniforms = {
  uMode: { value: 0 }, uPointScale: { value: 1.6 }, uPxPerUnit: { value: 500 },
  uLight: { value: new THREE.Vector3(0.5, 0.6, 0.6).normalize() }, uRelight: { value: 0 },
  uIsolate: { value: 0 }, uHasSeg: { value: 0 }, uSun: { value: 1 },
  uLCount: { value: 0 }, uLRange: { value: 1 },
  uLPos: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) },
  uLCol: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) },
  // shadows are ray-marched against the scene's own depth map, seen from the original camera
  uDepth: { value: null }, uDSize: { value: new THREE.Vector2(1, 1) }, uF: { value: 1 },
  uShadow: { value: 0.7 }, uSpec: { value: 0.35 }, uReach: { value: 5 },
  uBallCount: { value: 0 }, uBalls: { value: Array.from({ length: 32 }, () => new THREE.Vector4()) },
  // play: room darkness, glowing balls, flashlight, paint
  uDark: { value: 0 }, uTime: { value: 0 },
  uGlowCount: { value: 0 }, uGlowRange: { value: 1 },
  uGlowPos: { value: Array.from({ length: 16 }, () => new THREE.Vector3()) },
  uGlowCol: { value: Array.from({ length: 16 }, () => new THREE.Vector3()) },
  uFlashOn: { value: 0 }, uFlashPos: { value: new THREE.Vector3() }, uFlashDir: { value: new THREE.Vector3(0, 0, -1) },
  uFlashCos: { value: Math.cos(0.3) }, uFlashCol: { value: new THREE.Vector3(1.9, 1.78, 1.55) },
  uSplatCount: { value: 0 },
  uSplatPR: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) },
  uSplatCS: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) },
  uSplatNB: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) },
};
const material = new THREE.ShaderMaterial({
  uniforms, side: THREE.DoubleSide,
  vertexShader: /* glsl */`
    attribute vec3 aColor; attribute vec3 aSeg; attribute vec3 aNormal;
    attribute float aU; attribute float aSize;
    uniform int uMode; uniform float uPointScale, uPxPerUnit, uIsolate, uHasSeg;
    varying vec3 vBase; varying vec3 vN; varying vec3 vPos; varying float vHide; varying float vLit;
    vec3 rainbow(float t) {
      float h = clamp(t, 0.0, 1.0) * 0.83;
      vec3 c = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
      return mix(c, vec3(1.0), clamp(t - 1.0, 0.0, 1.0) * 0.8);
    }
    void main() {
      float segOn = step(0.16, max(aSeg.r, max(aSeg.g, aSeg.b)));
      vec3 base = aColor;
      if (uMode == 1) base = rainbow(aU);
      else if (uMode == 2) base = aNormal * 0.5 + 0.5;
      else if (uMode == 3) base = uHasSeg > 0.5 ? mix(aColor * 0.3, mix(aColor, aSeg, 0.7), segOn) : aColor;
      vBase = base; vN = aNormal; vPos = position;
      vLit = (uMode == 0 || uMode == 3) ? 1.0 : 0.0;
      vHide = uIsolate * uHasSeg * (1.0 - segOn);
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_Position = projectionMatrix * mv;
      gl_PointSize = max(1.0, aSize * uPointScale * uPxPerUnit / max(0.001, -mv.z));
    }`,
  fragmentShader: /* glsl */`
    uniform vec3 uLight; uniform float uSun, uRelight, uShadow, uSpec, uReach, uF, uLRange;
    uniform int uLCount; uniform vec3 uLPos[8]; uniform vec3 uLCol[8];
    uniform sampler2D uDepth; uniform vec2 uDSize;
    uniform int uBallCount; uniform vec4 uBalls[32];
    uniform float uDark, uTime, uGlowRange, uFlashOn, uFlashCos;
    uniform int uGlowCount; uniform vec3 uGlowPos[16]; uniform vec3 uGlowCol[16];
    uniform vec3 uFlashPos, uFlashDir, uFlashCol;
    uniform int uSplatCount; uniform vec4 uSplatPR[48]; uniform vec4 uSplatCS[48]; uniform vec4 uSplatNB[48];
    varying vec3 vBase; varying vec3 vN; varying vec3 vPos; varying float vHide; varying float vLit;

    // March from the surface towards the light. Each step is projected back into the
    // original photo; if the depth map says something sits in front of that step
    // (within a plausible thickness), the light is blocked.
    float shadow(vec3 P0, vec3 n, vec3 toLight, float jitter) {
      if (uShadow <= 0.0) return 1.0;
      float occ = 0.0;
      // start a little off the surface, so a flat wall does not shadow itself
      // through the small errors in its own depth
      vec3 P = P0 + n * (0.03 * max(-P0.z, 0.2));
      float prevBehind = 0.0, prevD = -1.0;
      for (int i = 0; i < 32; i++) {
        float t = (float(i) + 0.75 + 0.5 * jitter) / 32.0;
        vec3 S = P + toLight * t;
        float zs = -S.z;
        if (zs < 0.02) { prevD = -1.0; continue; }
        vec2 uv = (vec2(S.x, -S.y) / zs * uF + uDSize * 0.5) / uDSize;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { prevD = -1.0; continue; }
        float d = texture2D(uDepth, uv).r;
        if (d <= 0.0) { prevD = -1.0; continue; }
        float behind = zs - d;
        float lo = 0.04 * d, hi = 0.10 * d + 0.3;
        // Blocked if this step sits just behind the surface, or if the ray went
        // from in front of a surface to behind that same surface since the last
        // step (it passed through a wall, however far it has travelled since).
        bool crossed = prevD > 0.0 && prevBehind <= lo && behind > lo && abs(d - prevD) < 0.3 * d;
        if (crossed) occ = 1.0;
        else if (behind > lo && behind < hi) occ = max(occ, smoothstep(lo, lo * 3.0, behind));
        prevBehind = behind; prevD = d;
      }
      // basketballs: how close does the light ray pass to each ball? A wide
      // falloff around the ball's edge gives a soft-edged shadow.
      float len = length(toLight);
      vec3 dir = toLight / max(len, 1e-5);
      for (int i = 0; i < 32; i++) {
        if (i >= uBallCount) break;
        vec3 c = uBalls[i].xyz - P;
        float r = uBalls[i].w;
        float t = clamp(dot(c, dir), 0.0, len);
        if (t <= r * 0.2) continue;
        float miss = length(c - dir * t);
        occ = max(occ, 1.0 - smoothstep(r * 0.45, r * 1.35, miss));
      }
      return 1.0 - uShadow * occ;
    }

    float h11(float x) { return fract(sin(x * 91.3458) * 47453.5453); }

    // How much of a paint splat covers this point. The splat lives in the plane
    // it hit: a lumpy blob with spikes, a ring of thrown droplets around it and,
    // on walls, drips that run down as the splat ages.
    float splat(vec3 p, vec4 pr, vec4 nb, float seed) {
      vec3 d = p - pr.xyz; float R = pr.w;
      if (dot(d, d) > 12.0 * R * R) return 0.0;
      vec3 sn = nb.xyz;
      float h = dot(d, sn) / R;
      if (abs(h) > 0.9) return 0.0;
      vec3 gt = vec3(0.0, -1.0, 0.0) + sn * sn.y;          // gravity, along the surface
      float wall = length(gt);
      vec3 dn = wall > 0.05 ? gt / wall : normalize(cross(sn, vec3(1.0, 0.0, 0.0)));
      vec3 ax = cross(dn, sn);
      float age = uTime - nb.w;
      float grow = 0.3 + 0.7 * smoothstep(0.0, 0.14, age);
      vec2 q = vec2(dot(d, ax), -dot(d, dn)) / (R * grow);
      float r = length(q), a = atan(q.y, q.x), s1 = seed * 6.2831853;
      float edge = 0.6 + 0.15 * sin(3.0 * a + s1) + 0.09 * sin(5.0 * a + s1 * 2.3) + 0.06 * sin(8.0 * a + s1 * 3.7);
      float N = 6.0 + floor(h11(seed + 0.3) * 6.0);
      edge += 0.55 * pow(0.5 + 0.5 * sin(N * a + s1 * 5.1), 7.0) * (0.6 + 0.4 * sin(2.0 * a + s1));
      float cov = 1.0 - smoothstep(edge - 0.05, edge + 0.02, r);
      for (int k = 0; k < 2; k++) {
        float fk = float(k), K = k == 0 ? 9.0 : 13.0;
        float ci = floor((a / 6.2831853 + 0.5) * K);
        float hh = h11(ci * 1.7 + seed * 31.0 + fk * 7.0), h2 = h11(ci * 3.1 + seed * 17.0 + fk * 3.0);
        if (hh < 0.25) continue;
        float ca = (ci + 0.3 + 0.4 * h2) / K * 6.2831853 - 3.14159265;
        float cr = 1.25 + 1.5 * h2 * hh + fk * 0.3;
        float sz = 0.05 + 0.13 * hh * (1.0 - 0.3 * fk);
        cov = max(cov, 1.0 - smoothstep(sz * 0.75, sz, length(q - cr * vec2(cos(ca), sin(ca)))));
      }
      if (wall > 0.35) {
        float run = wall * (1.0 - exp(-age * 0.7));
        for (int k = 0; k < 4; k++) {
          float fk = float(k);
          float x = h11(seed * 13.0 + fk * 2.9) - 0.5;
          float L = (0.5 + 2.6 * h11(seed * 5.0 + fk * 1.3)) * run;
          float w = 0.05 + 0.06 * h11(seed * 7.0 + fk);
          vec2 e = q - vec2(x, clamp(q.y, -L, 0.0));
          float wd = w * (0.75 + 0.45 * smoothstep(-L + 0.25, -L, q.y)); // a fatter bead at the tip
          cov = max(cov, 1.0 - smoothstep(wd * 0.7, wd, length(e)));
        }
      }
      return cov * (1.0 - smoothstep(0.6, 0.9, abs(h)));
    }

    void main() {
      if (vHide > 0.01) discard;
      vec3 base = vBase;
      vec3 col = base;
      if (vLit > 0.5) {
        vec3 n = normalize(vN);
        vec3 V = normalize(cameraPosition - vPos);
        float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        float gloss = 0.0;
        for (int i = 0; i < 48; i++) {
          if (i >= uSplatCount) break;
          float c = splat(vPos, uSplatPR[i], uSplatNB[i], uSplatCS[i].w);
          if (c > 0.0) { base = mix(base, uSplatCS[i].rgb, c * 0.94); gloss = max(gloss, c); }
        }
        col = base;
        float shine = uSpec + 0.6 * gloss;
        if (uRelight > 0.0) {
          vec3 diff = vec3(0.3 - 0.18 * (1.0 - min(uSun, 1.0)));
          vec3 spec = vec3(0.0);
          if (uSun > 0.0) {
            float nd = max(dot(n, uLight), 0.0);
            float sh = nd > 0.0 ? shadow(vPos, n, uLight * uReach, jit) : 1.0;
            diff += 1.25 * uSun * nd * sh;
            spec += uSun * sh * step(0.001, nd) * pow(max(dot(n, normalize(uLight + V)), 0.0), 40.0);
          }
          for (int i = 0; i < 8; i++) {
            if (i >= uLCount) break;
            vec3 d = uLPos[i] - vPos;
            float dist = length(d), r = dist / uLRange;
            vec3 L = d / max(dist, 1e-5);
            float nd = max(dot(n, L), 0.0);
            if (nd <= 0.0) continue;
            float att = 1.0 / (1.0 + r * r);
            float sh = shadow(vPos, n, d, jit);
            diff += uLCol[i] * nd * att * sh;
            spec += uLCol[i] * att * sh * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
          }
          col = mix(base, base * diff + spec * shine, uRelight);
        }
        col *= 1.0 - 0.96 * uDark;
        // light that works whether or not Relight is on: glowing balls and the flashlight
        vec3 extra = vec3(0.0), espec = vec3(0.0);
        for (int i = 0; i < 16; i++) {
          if (i >= uGlowCount) break;
          vec3 d = uGlowPos[i] - vPos;
          float dist = length(d), r = dist / uGlowRange;
          vec3 L = d / max(dist, 1e-5);
          float nd = 0.25 + 0.75 * max(dot(n, L), 0.0);
          float att = 1.0 / (1.0 + r * r * r);
          extra += uGlowCol[i] * nd * att * 1.7;
          espec += uGlowCol[i] * att * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
        }
        if (uFlashOn > 0.0) {
          vec3 d = uFlashPos - vPos;
          float dist = length(d);
          vec3 L = d / max(dist, 1e-5);
          float ca = dot(-L, uFlashDir);
          float cone = smoothstep(uFlashCos, mix(uFlashCos, 1.0, 0.45), ca);
          if (cone > 0.0) {
            float hot = 0.75 + 0.6 * smoothstep(mix(uFlashCos, 1.0, 0.7), 1.0, ca);
            float nd = 0.12 + 0.88 * max(dot(n, L), 0.0);
            float r = dist / uReach;
            float att = 1.0 / (1.0 + 1.2 * r * r);
            float sh = shadow(vPos, n, d, jit);
            vec3 f = uFlashCol * (uFlashOn * cone * hot * att * sh);
            extra += f * nd * 2.0;
            espec += f * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
          }
        }
        col += base * extra + espec * shine;
      }
      gl_FragColor = vec4(col, 1.0);
    }`,
});

let sceneScale = 5, home = null;

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(1, r.height);
  camera.updateProjectionMatrix();
  uniforms.uPxPerUnit.value = (r.height * renderer.getPixelRatio()) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
}
new ResizeObserver(resize).observe(canvas.parentElement);

// ---------- geometry ----------
// Turn one depth layer into a point set and a triangle surface.
function makeLayer(o) {
  const { W, H, L, f, logR, include, breaks, metric } = o, N = W * H;
  const { bR, bD } = breaks;
  // a pixel cut off from both neighbours along an axis is a stray blend of near and far
  const index = new Int32Array(N).fill(-1);
  let count = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (L[p] !== L[p] || (include && !include[p])) continue;
    const cutX = bR[p] && (x === 0 || bR[p - 1]), cutY = bD[p] && (y === 0 || bD[p - W]);
    if ((cutX && x > 0 && x < W - 1) || (cutY && y > 0 && y < H - 1)) continue;
    index[p] = count++;
  }
  const pos = new Float32Array(count * 3), nrm = new Float32Array(count * 3);
  const cA = new Uint8Array(count * 3), sA = new Uint8Array(count * 3);
  const uA = new Float32Array(count), size = new Float32Array(count);
  const derive = new Uint8Array(count);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x, i = index[p];
    if (i < 0) continue;
    const d = Math.exp(L[p]), i3 = i * 3, p4 = p * 4;
    pos[i3] = (x + 0.5 - W / 2) / f * d;
    pos[i3 + 1] = -(y + 0.5 - H / 2) / f * d;
    pos[i3 + 2] = -d;
    size[i] = d / f;
    uA[i] = metric ? metresToW(d) * 1.17 : L[p] / logR;
    const alt = o.altMask && o.altMask[p];
    const c = alt ? o.altColor : o.color;
    if (c) { cA[i3] = c[p4]; cA[i3 + 1] = c[p4 + 1]; cA[i3 + 2] = c[p4 + 2]; }
    if (o.seg && !alt) { sA[i3] = o.seg[p4]; sA[i3 + 1] = o.seg[p4 + 1]; sA[i3 + 2] = o.seg[p4 + 2]; }
    if (o.nor && !alt) {
      const nx = NORMAL_X * (o.nor[p4] / 127.5 - 1), ny = o.nor[p4 + 1] / 127.5 - 1, nz = o.nor[p4 + 2] / 127.5 - 1;
      const l = Math.hypot(nx, ny, nz) || 1;
      nrm[i3] = nx / l; nrm[i3 + 1] = ny / l; nrm[i3 + 2] = nz / l;
    } else derive[i] = 1;
  }
  const idx = new Uint32Array((W - 1) * (H - 1) * 6);
  let t = 0;
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const a = y * W + x, b = a + 1, c = a + W, d = c + 1;
    const ia = index[a], ib = index[b], ic = index[c], id = index[d];
    if (ia >= 0 && ib >= 0 && ic >= 0 && !bR[a] && !bD[a]) { idx[t++] = ia; idx[t++] = ic; idx[t++] = ib; }
    if (ib >= 0 && ic >= 0 && id >= 0 && !bR[c] && !bD[b]) { idx[t++] = ib; idx[t++] = ic; idx[t++] = id; }
  }
  const tri = idx.subarray(0, t);
  if (derive.some(v => v)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(tri, 1));
    g.computeVertexNormals();
    const n = g.attributes.normal.array;
    for (let i = 0; i < count; i++) {
      if (!derive[i]) continue;
      const i3 = i * 3, s = n[i3 + 2] < 0 ? -1 : 1; // face the original camera
      nrm[i3] = n[i3] * s; nrm[i3 + 1] = n[i3 + 1] * s; nrm[i3 + 2] = n[i3 + 2] * s;
    }
    g.dispose();
  }
  const attrs = {
    position: new THREE.BufferAttribute(pos, 3), aNormal: new THREE.BufferAttribute(nrm, 3),
    aColor: new THREE.BufferAttribute(cA, 3, true), aSeg: new THREE.BufferAttribute(sA, 3, true),
    aU: new THREE.BufferAttribute(uA, 1), aSize: new THREE.BufferAttribute(size, 1),
  };
  const gp = new THREE.BufferGeometry(), gm = new THREE.BufferGeometry();
  for (const key in attrs) { gp.setAttribute(key, attrs[key]); gm.setAttribute(key, attrs[key]); }
  gm.setIndex(new THREE.BufferAttribute(tri, 1));
  const points = new THREE.Points(gp, material), surface = new THREE.Mesh(gm, material);
  points.frustumCulled = surface.frustumCulled = false;
  return { points, surface, count, tris: t / 3 };
}

let layers = []; // [{points, surface, role}]

function build(keepView) {
  const ref = maps.color || maps.depth || maps.normals || maps.segments || maps.background;
  $('empty').style.display = ref ? 'none' : 'grid';
  for (const l of layers) { scene.remove(l.points, l.surface); l.points.geometry.dispose(); l.surface.geometry.dispose(); }
  layers = [];
  if (!ref) { $('stats').textContent = ''; home = null; return; }

  const t0 = performance.now();
  const iw = ref.img.naturalWidth, ih = ref.img.naturalHeight, k = P.detail / Math.max(iw, ih);
  const W = Math.max(2, Math.round(iw * k)), H = Math.max(2, Math.round(ih * k)), N = W * H;
  const ras = (m, smooth) => m ? rasterize(m.img, W, H, smooth) : null;
  const col = ras(maps.color, true), dep = ras(maps.depth, false), nor = ras(maps.normals, false);
  const seg = ras(maps.segments, false), bcol = ras(maps.background, true), bdep = ras(maps.bgdepth, false);
  // decode a depth map to u (0 near .. 1 far end of the scale, NaN unusable, Infinity sky)
  const decode = (data) => {
    const d = decodeDepth(data, N, P.encoding);
    return { u: P.smooth > 0 ? smoothDepth(d.u, W, H, P.smooth) : d.u, mode: d.mode };
  };
  const D = dep ? decode(dep) : null;
  const encoding = D ? D.mode : 'none';

  const f = (W / 2) / Math.tan(THREE.MathUtils.degToRad(P.fov) / 2);
  const g = nor && dep ? normalGradients(nor, W, H, f) : null;

  let fitNote = '';
  // rainbow maps decode straight to metres; gray maps have no scale, so the
  // depth range and curve controls apply to those only
  const metric = encoding === 'rainbow';
  const logR = Math.log(P.range), T = Math.log(1 + P.edge) * (metric ? 1 : logR / Math.log(25));

  const toLog = ({ u }) => {
    let uMax = 0;
    for (let p = 0; p < N; p++) if (isFinite(u[p]) && u[p] > uMax) uMax = u[p];
    const L = new Float32Array(N);
    const skyL = metric ? Math.log(Math.max(0.05, wToMetres(uMax)) * 1.4) : 0;
    for (let p = 0; p < N; p++) {
      let v = u[p];
      if (metric) {
        L[p] = v === Infinity ? (P.sky === 'backdrop' ? skyL : NaN) : v !== v ? NaN : Math.log(Math.max(0.05, wToMetres(v)));
        continue;
      }
      if (v === Infinity) v = P.sky === 'backdrop' ? uMax + 0.12 : NaN;
      L[p] = v !== v ? NaN : (P.curve === 'log' ? logR * v : Math.log(1 + v * (P.range - 1)));
    }
    return L;
  };
  let L = D ? toLog(D) : new Float32Array(N).fill(logR * 0.5);

  // correct the depth map's offset so its slopes agree with the normals
  let shift = 0;
  if (metric && g && P.shiftFix) {
    const c = estimateShift(L, g, W, H);
    if (c) {
      let zMin = Infinity;
      for (let p = 0; p < N; p++) if (L[p] === L[p] && L[p] < zMin) zMin = L[p];
      shift = Math.max(0.1 - Math.exp(zMin), Math.min(10, c.shift)); // never push anything behind the camera
      for (let p = 0; p < N; p++) if (L[p] === L[p]) L[p] = Math.log(Math.exp(L[p]) + shift);
      fitNote = ` · depth offset ${shift >= 0 ? '+' : ''}${shift.toFixed(1)} m from normals`;
    }
  }

  // normals sharpen the depth and tell real breaks from steep but continuous surfaces
  const refined = g && P.refine > 0;
  if (refined) L = refineWithNormals(L, W, H, g, P.refine, T);

  const shown = col || dep || nor || seg || bcol;
  let note = '';
  if (bcol && bdep && dep) {
    const B = fitBackground(L, toLog(decode(bdep)).map(v => v === v ? Math.log(Math.max(0.05, Math.exp(v) + shift)) : v), col, bcol, W, H);
    // background: the scene itself where nothing is in front, the filled-in layer elsewhere
    const gb = g ? { gx: Float32Array.from(g.gx), gy: Float32Array.from(g.gy) } : null;
    if (gb) for (let p = 0; p < N; p++) if (B.mask[p]) { gb.gx[p] = 0; gb.gy[p] = 0; }
    const bg = makeLayer({ W, H, L: B.Lbg, f, logR, metric, color: shown, altColor: bcol, altMask: B.mask, nor, seg,
      breaks: findBreaks(B.Lbg, W, H, gb, T) });
    const fg = makeLayer({ W, H, L, f, logR, metric, include: B.raw, color: shown, nor, seg, breaks: findBreaks(L, W, H, g, T) });
    layers.push({ ...bg, role: 'bg' }, { ...fg, role: 'fg' });
    note = ` · background fills ${Math.round(B.covered * 100)}% behind objects`;
  } else {
    layers.push({ ...makeLayer({ W, H, L, f, logR, metric, color: shown, nor, seg, breaks: findBreaks(L, W, H, g, T) }), role: 'all' });
    if (bcol || bdep) note = ' · background needs both its picture and its depth';
  }
  for (const l of layers) scene.add(l.points, l.surface);

  const zs = [];
  for (let p = 0; p < N; p += 37) if (L[p] === L[p]) zs.push(Math.exp(L[p]));
  zs.sort((a, b) => a - b);
  const zMed = zs.length ? zs[zs.length >> 1] : 5;
  sceneScale = zMed;
  // start where the picture was taken, with a matching lens, so the first view is the photo itself
  home = { pos: new THREE.Vector3(0, 0, 0), target: new THREE.Vector3(0, 0, -zMed) };
  const vfov = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(P.fov) / 2) * H / W);
  const fit = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(P.fov) / 2) / camera.aspect);
  camera.fov = THREE.MathUtils.radToDeg(Math.max(vfov, fit)) * 1.04;
  resize();
  camera.near = Math.max(0.005, zMed / 400);
  camera.far = (zs.length ? zs[zs.length - 1] : 50) * 40 + 100;
  camera.updateProjectionMatrix();
  if (!keepView) resetView();

  uniforms.uHasSeg.value = seg ? 1 : 0;
  // depth as seen from the original camera, for shadow marching
  const zTex = new Float32Array(N);
  for (let p = 0; p < N; p++) zTex[p] = L[p] === L[p] ? Math.exp(L[p]) : 0;
  if (uniforms.uDepth.value) uniforms.uDepth.value.dispose();
  const tex = new THREE.DataTexture(zTex, W, H, THREE.RedFormat, THREE.FloatType);
  tex.minFilter = tex.magFilter = THREE.NearestFilter; tex.needsUpdate = true;
  uniforms.uDepth.value = tex; uniforms.uDSize.value.set(W, H); uniforms.uF.value = f;
  uniforms.uReach.value = zMed * 1.5;
  // the same depth surface is what the basketballs bounce off
  if (!keepView) { balls.clear(); paint.clear(); }
  balls.setSurface({ z: zTex, W, H, f, unit: metric ? 1 : zMed / 4 });
  uniforms.uGlowRange.value = 1.1 * balls.unit;
  applyView();
  const count = layers.reduce((a, l) => a + l.count, 0), tris = layers.reduce((a, l) => a + l.tris, 0);
  const ms = Math.round(performance.now() - t0);
  $('stats').textContent =
    `${count.toLocaleString()} points · ${tris.toLocaleString()} triangles · ${W}×${H} · ` +
    `${encoding === 'none' ? 'no depth map yet, flat sheet' : metric ? 'metric depth ' + zs[0].toFixed(1) + '–' + zs[zs.length - 1].toFixed(0) + ' m' : encoding + ' depth'} · ` +
    `${nor ? (refined ? 'refined with normals' : 'map normals') : 'derived normals'}${fitNote}${note} · ${ms} ms`;
  window.__cloud = { count, triangles: tris, W, H, encoding, zMed, layers: layers.map(l => l.role), refined };
}

function applyView() {
  for (const l of layers) {
    const on = l.role !== 'fg' || P.showFg;
    l.points.visible = on && P.surface === 'points';
    l.surface.visible = on && P.surface === 'mesh';
  }
  uniforms.uMode.value = P.mode;
  uniforms.uPointScale.value = P.psize;
  uniforms.uRelight.value = P.relight;
  uniforms.uSun.value = P.sun;
  uniforms.uShadow.value = P.shadow;
  uniforms.uSpec.value = P.spec;
  syncLights();
  uniforms.uIsolate.value = P.isolate ? 1 : 0;
  const a = THREE.MathUtils.degToRad(P.langle);
  uniforms.uLight.value.set(Math.sin(a), 0.55, Math.cos(a)).normalize();
}

function resetView() {
  if (!home) return;
  camera.position.copy(home.pos);
  controls.target.copy(home.target);
  controls.update();
  swayT = 0; swayOff.set(0, 0, 0);
}

// ---------- lights ----------
// Coloured point lights you can add, recolour, delete and drag around the scene.
const LIGHT_COLORS = ['#ffb347', '#6ec6ff', '#ff6b9d', '#9dff8a', '#c79bff', '#fff2cc', '#ff7043', '#40e0d0'];
const lights = []; // {color, strength, gizmo}
const gizmoGeo = new THREE.SphereGeometry(1, 20, 14);
let selected = -1;

function syncLights() {
  uniforms.uLCount.value = lights.length;
  uniforms.uLRange.value = sceneScale * 0.55;
  const c = new THREE.Color();
  lights.forEach((l, i) => {
    uniforms.uLPos.value[i].copy(l.gizmo.position);
    c.set(l.color);
    uniforms.uLCol.value[i].set(c.r, c.g, c.b).multiplyScalar(l.strength * 3);
    l.gizmo.material.color.set(l.color);
    l.gizmo.scale.setScalar(sceneScale * (i === selected ? 0.022 : 0.017));
    l.gizmo.children[0].visible = i === selected;
  });
}

function addLight() {
  if (lights.length >= 8) return;
  const color = LIGHT_COLORS[lights.length % LIGHT_COLORS.length];
  const gizmo = new THREE.Mesh(gizmoGeo, new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }));
  const ring = new THREE.Mesh(new THREE.SphereGeometry(1.6, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, depthTest: false, transparent: true, opacity: 0.35 }));
  ring.renderOrder = 10; gizmo.add(ring);
  gizmo.renderOrder = 11;
  // drop it a little in front of the viewer, each new one offset so they do not stack
  const dir = new THREE.Vector3(); camera.getWorldDirection(dir);
  const side = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
  gizmo.position.copy(camera.position).addScaledVector(dir, sceneScale * 0.75)
    .addScaledVector(side, sceneScale * 0.18 * ((lights.length % 3) - 1)).addScaledVector(camera.up, sceneScale * 0.12);
  scene.add(gizmo);
  lights.push({ color, strength: 1, gizmo });
  selected = lights.length - 1;
  if (P.relight < 0.05) { P.relight = 0.85; $('relight').value = 0.85; } // otherwise the new light would do nothing
  swaying = false;
  drawLights(); applyView();
}

function removeLight(i) {
  const [l] = lights.splice(i, 1);
  scene.remove(l.gizmo); l.gizmo.material.dispose();
  selected = Math.min(selected, lights.length - 1);
  drawLights(); applyView();
}

function drawLights() {
  const root = $('lights');
  root.innerHTML = '';
  lights.forEach((l, i) => {
    const row = document.createElement('div');
    row.className = 'light' + (i === selected ? ' sel' : '');
    row.innerHTML = `<input type="color" value="${l.color}" title="Colour">
      <input type="range" min="0" max="3" step="0.05" value="${l.strength}" title="Strength">
      <button title="Delete light">×</button>`;
    const [col, str, del] = row.children;
    col.addEventListener('input', () => { l.color = col.value; syncLights(); });
    str.addEventListener('input', () => { l.strength = +str.value; syncLights(); });
    del.addEventListener('click', e => { e.stopPropagation(); removeLight(i); });
    row.addEventListener('pointerdown', () => { if (selected !== i) { selected = i; syncLights(); attachGizmo();
      root.querySelectorAll('.light').forEach((r, j) => r.classList.toggle('sel', j === i)); } });
    root.append(row);
  });
  attachGizmo();
  $('addLight').disabled = lights.length >= 8;
  $('lightHint').style.display = lights.length ? 'block' : 'none';
}
$('addLight').addEventListener('click', addLight);

// Move gizmo: red/green/blue arrows slide the selected light along one axis,
// the small squares slide it on a plane, the centre moves it freely.
const gizmo3d = new TransformControls(camera, canvas);
gizmo3d.setMode('translate');
gizmo3d.setSize(0.8);
scene.add(gizmo3d.getHelper());
// keep one arrowhead per axis: drop the mirrored ones on the opposite side
{
  const t = gizmo3d._gizmo.gizmo.translate, drop = [];
  for (const m of t.children) {
    if (!m.isMesh || !['X', 'Y', 'Z'].includes(m.name)) continue;
    m.geometry.computeBoundingBox();
    const c = m.geometry.boundingBox.getCenter(new THREE.Vector3());
    if (c[m.name.toLowerCase()] < -0.01) drop.push(m);
  }
  drop.forEach(m => t.remove(m));
}
gizmo3d.addEventListener('dragging-changed', e => { controls.enabled = !e.value; interacting = e.value; });
gizmo3d.addEventListener('change', () => { if (gizmo3d.object) syncLights(); });
function attachGizmo() {
  if (selected >= 0 && lights[selected]) gizmo3d.attach(lights[selected].gizmo); else gizmo3d.detach();
}

// clicking a light's dot in the view selects it and moves the gizmo onto it
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pick(e) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  let best = -1, bestD = Infinity;
  lights.forEach((l, i) => {
    const d = ray.ray.distanceToPoint(l.gizmo.position), reach = l.gizmo.scale.x * 2.2;
    if (d < reach && d < bestD) { best = i; bestD = d; }
  });
  return best;
}
canvas.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  const i = pick(e);
  if (i < 0 || i === selected) return; // the selected light is handled by its gizmo
  e.stopImmediatePropagation(); e.preventDefault();
  selected = i; swaying = false;
  drawLights(); syncLights();
}, true);

// ---------- play: basketballs, glowing balls, paintballs, flashlight ----------
// B / G / P throw one where the pointer is aiming (or straight ahead). The buttons
// arm the mouse instead: click, or hold, in the scene to throw along that ray.
let clock = 0;
const paint = createPaint(scene, uniforms);
const balls = createBalls(scene, { onPaint: (p, n, rgb, vIn, unit) => paint.add(p, n, rgb, vIn, unit, clock) });
window.__balls = balls; window.__u = uniforms; window.__paint = paint;
const KINDS = { basket: ['throwBasket', 'Basketballs', 'B'], glow: ['throwGlow', 'Glow balls', 'G'], paint: ['throwPaint', 'Paintballs', 'P'] };
let aimKind = null, fireTimer = 0, flashOn = false, darkBefore = null;
const pointerNdc = new THREE.Vector2(0, 0);
let pointerOver = false;
const setPointer = e => {
  const r = canvas.getBoundingClientRect();
  pointerNdc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  pointerOver = true;
};
canvas.addEventListener('pointermove', setPointer);
canvas.addEventListener('pointerleave', () => { pointerOver = false; });

function setDark(v) {
  P.dark = v; $('dark').value = v;
  uniforms.uDark.value = v;
  balls.setAmbient(1 - 0.93 * v);
  renderer.setClearColor(new THREE.Color(0x0d0f12).multiplyScalar(1 - 0.9 * v));
}
// glowing balls and the flashlight only read well in a dim room: dim it for
// them, and put it back when they are gone
function autoDark(v) { if (P.dark < v - 0.2) { if (darkBefore === null) darkBefore = P.dark; setDark(v); } }
function restoreDark() { if (darkBefore !== null && !flashOn && !balls.glowCount) { setDark(darkBefore); darkBefore = null; } }
$('dark').addEventListener('input', e => { darkBefore = null; setDark(+e.target.value); });

const throwRay = new THREE.Raycaster();
function throwBall(kind) {
  if (!home) return;
  throwRay.setFromCamera(pointerOver ? pointerNdc : new THREE.Vector2(0, 0), camera);
  balls.throwBall(camera.position, throwRay.ray.direction, kind);
  if (kind === 'glow') autoDark(0.75);
}
function setAim(kind) {
  aimKind = kind; clearInterval(fireTimer);
  for (const k in KINDS) {
    const [id, label, key] = KINDS[k];
    $(id).classList.toggle('on', k === kind);
    $(id).textContent = `${label} · ${key}`;
  }
  $('playHint').textContent = kind
    ? 'Click or hold in the scene to throw. Esc to stop.'
    : 'Press the key to throw one where the pointer is aiming, or pick a button and click in the scene.';
  canvas.style.cursor = kind ? 'crosshair' : '';
}
for (const k in KINDS) $(KINDS[k][0]).addEventListener('click', () => setAim(aimKind === k ? null : k));
function setFlash(on) {
  flashOn = on;
  $('flash').classList.toggle('on', on);
  if (on) autoDark(0.9); else restoreDark();
}
$('flash').addEventListener('click', () => setFlash(!flashOn));
$('clearBalls').addEventListener('click', () => { balls.clear(); restoreDark(); });
$('clearPaint').addEventListener('click', () => paint.clear());
canvas.addEventListener('pointerdown', e => {
  if (!aimKind || e.button !== 0) return;
  e.stopImmediatePropagation(); e.preventDefault();
  setPointer(e);
  const kind = aimKind;
  throwBall(kind);
  clearInterval(fireTimer);
  fireTimer = setInterval(() => throwBall(kind), kind === 'paint' ? 90 : 170);
}, true);
addEventListener('pointerup', () => clearInterval(fireTimer));
addEventListener('blur', () => clearInterval(fireTimer));
addEventListener('keydown', e => {
  if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'b') throwBall('basket');
  else if (k === 'g') throwBall('glow');
  else if (k === 'p') throwBall('paint');
  else if (k === 'f' && !e.repeat) setFlash(!flashOn);
  else if (k === 'escape' && aimKind) setAim(null);
});
// the flashlight is held a little to the right of and below the camera, so the
// shadows it throws are visible, and it points where the pointer is
const flashSpot = new THREE.SpotLight(0xfff0d2, 0, 0, 0.3, 0.5, 0); // lights the balls; the scene shader does its own
scene.add(flashSpot, flashSpot.target);
const flashDir = new THREE.Vector3(0, 0, -1), flashRay = new THREE.Raycaster();
let flashAmt = 0;
function updateFlash(dt) {
  flashAmt += ((flashOn ? 1 : 0) - flashAmt) * Math.min(1, dt * 10);
  uniforms.uFlashOn.value = flashAmt < 0.003 ? 0 : flashAmt * (0.97 + 0.03 * Math.sin(clock * 37));
  flashSpot.intensity = 6 * flashAmt;
  if (!uniforms.uFlashOn.value) return;
  const u = balls.unit;
  flashRay.setFromCamera(pointerOver ? pointerNdc : new THREE.Vector2(0, 0), camera);
  flashDir.lerp(flashRay.ray.direction, Math.min(1, dt * 14)).normalize();
  camera.getWorldDirection(fwd);
  right.crossVectors(fwd, camera.up).normalize();
  const pos = uniforms.uFlashPos.value.copy(camera.position).addScaledVector(right, 0.22 * u).addScaledVector(camera.up, -0.16 * u);
  uniforms.uFlashDir.value.copy(flashDir);
  flashSpot.position.copy(pos);
  flashSpot.target.position.copy(pos).add(flashDir);
}

// ---------- animation ----------
let swaying = true, swayT = 0, last = performance.now(), shownCount = 0;
let interacting = false, swayAmt = 0;
const swayOff = new THREE.Vector3(), swayUp = new THREE.Vector3();
controls.addEventListener('start', () => { interacting = true; });
controls.addEventListener('end', () => { interacting = false; });
const keys = new Set();
addEventListener('keydown', e => { if (!/INPUT|SELECT/.test(e.target.tagName)) keys.add(e.key.toLowerCase()); });
addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));
const fwd = new THREE.Vector3(), right = new THREE.Vector3(), move = new THREE.Vector3();

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (!window.__manual) tick(dt);
  requestAnimationFrame(frame);
}
function tick(dt) {
  if (keys.size && home) {
    camera.getWorldDirection(fwd);
    right.crossVectors(fwd, camera.up).normalize();
    move.set(0, 0, 0);
    if (keys.has('w')) move.add(fwd);
    if (keys.has('s')) move.sub(fwd);
    if (keys.has('d')) move.add(right);
    if (keys.has('a')) move.sub(right);
    if (keys.has('e')) move.y += 1;
    if (keys.has('q')) move.y -= 1;
    if (move.lengthSq()) {
      move.normalize().multiplyScalar(sceneScale * 0.6 * dt);
      camera.position.add(move); controls.target.add(move); swaying = false;
    }
  }
  // Sway is a small offset laid on top of wherever the user has put the camera,
  // so it carries on after orbiting, panning, zooming or flying. It eases out
  // while the mouse is held and back in on release.
  camera.position.sub(swayOff);
  controls.update();
  swayAmt += ((P.sway && !interacting ? 1 : 0) - swayAmt) * Math.min(1, dt * 3);
  if (swayAmt > 0.001 && home) {
    swayT += dt;
    const r = camera.position.distanceTo(controls.target);
    camera.getWorldDirection(fwd);
    right.crossVectors(fwd, camera.up).normalize();
    swayUp.crossVectors(right, fwd);
    swayOff.copy(right).multiplyScalar(Math.sin(swayT * 0.7) * 0.16 * r * swayAmt)
      .addScaledVector(swayUp, Math.sin(swayT * 0.45) * 0.05 * r * swayAmt);
  } else swayOff.set(0, 0, 0);
  camera.position.add(swayOff);
  camera.lookAt(controls.target);
  clock += dt; uniforms.uTime.value = clock;
  balls.step(dt);
  paint.step(dt, balls.unit);
  uniforms.uBallCount.value = balls.fill(uniforms.uBalls.value);
  uniforms.uGlowCount.value = balls.fillGlow(uniforms.uGlowPos.value, uniforms.uGlowCol.value);
  updateFlash(dt);
  const inPlay = balls.count;
  if (inPlay !== shownCount) { shownCount = inPlay; $('ballCount').textContent = inPlay ? `${inPlay} in play` : ''; if (!inPlay) restoreDark(); }
  renderer.render(scene, camera);
}
// Hooks for scripted recording: set window.__manual and call tick(dt) to render
// one frame at a time at any size, independent of the display.
window.__demo = {
  THREE, P, uniforms, camera, controls, lights, renderer, canvas, balls, paint,
  tick, applyView, addLight, removeLight, syncLights, setDark, setFlash, loadSample, resetView,
  select(i) { selected = i; drawLights(); syncLights(); },
  point(x, y) { pointerNdc.set(x, y); pointerOver = true; },
  setCam(pos, target) { camera.position.copy(pos).add(swayOff); controls.target.copy(target); },
  size(w, h) {
    renderer.setPixelRatio(1); renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    uniforms.uPxPerUnit.value = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
  },
  get scale() { return sceneScale; }, get home() { return home; },
};

// ---------- maps in and out ----------
function setMap(type, img, url) {
  if (maps[type] && maps[type].url.startsWith('blob:')) URL.revokeObjectURL(maps[type].url);
  maps[type] = img ? { img, url } : null;
  drawSlots();
}

async function addFiles(files, forced) {
  const imgs = [...files].filter(f => f.type.startsWith('image/'));
  if (!imgs.length) return;
  const hadAny = TYPES.some(t => maps[t]);
  const taken = new Set();
  for (const file of imgs) {
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImage(url);
      let type = forced || classify(img, file.name);
      // two files guessed as the same kind in one drop: put the second in a free slot
      if (!forced && taken.has(type)) {
        if (type === 'color') type = 'background';        // second picture: the emptied scene
        else if (type === 'depth') type = 'bgdepth';      // second depth map: depth of the emptied scene
        else type = TYPES.find(t => !taken.has(t) && !maps[t]) || type;
      }
      taken.add(type);
      setMap(type, img, url);
    } catch { URL.revokeObjectURL(url); }
  }
  document.querySelectorAll('#samples button').forEach(x => x.classList.remove('on'));
  // a new picture or depth map is a new scene: go back to the starting view
  build(hadAny && !taken.has('color') && !taken.has('depth'));
}

async function loadSample(dir) {
  const base = `${import.meta.env.BASE_URL}samples/${dir}/`;
  const files = { color: 'color.jpg', depth: 'depth.png', normals: 'normals.png', segments: 'segments.png',
    background: 'background.jpg', bgdepth: 'bgdepth.png' };
  for (const t of TYPES) setMap(t, null);
  await Promise.all(TYPES.map(async t => {
    try { const url = base + files[t]; setMap(t, await loadImage(url), url); } catch { /* map not in this sample */ }
  }));
  build(false);
}

function drawSlots() {
  const root = $('slots');
  root.innerHTML = '';
  for (const t of TYPES) {
    const el = document.createElement('div');
    el.className = 'slot' + (maps[t] ? ' filled' : '');
    el.innerHTML = maps[t]
      ? `<img src="${maps[t].url}" alt=""><span class="name">${LABEL[t]}</span><button class="x" title="Remove">×</button>`
      : `<span class="hint">Drop or click</span><span class="name">${LABEL[t]}</span>`;
    el.addEventListener('click', e => {
      if (e.target.classList.contains('x')) { setMap(t, null); build(true); return; }
      pickFor = t; $('file').click();
    });
    el.addEventListener('dragover', e => { e.preventDefault(); el.classList.add('over'); });
    el.addEventListener('dragleave', () => el.classList.remove('over'));
    el.addEventListener('drop', e => {
      e.preventDefault(); e.stopPropagation(); document.body.classList.remove('dragging');
      addFiles(e.dataTransfer.files, t);
    });
    root.append(el);
  }
}
let pickFor = null;
$('file').addEventListener('change', e => { addFiles(e.target.files, pickFor); e.target.value = ''; });

let dragDepth = 0;
addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; document.body.classList.add('dragging'); });
addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('dragging'); } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove('dragging');
  addFiles(e.dataTransfer.files, null);
});

// ---------- controls ----------
for (const [name, dir] of Object.entries(SAMPLES)) {
  const b = document.createElement('button');
  b.textContent = name;
  b.addEventListener('click', () => {
    document.querySelectorAll('#samples button').forEach(x => x.classList.toggle('on', x === b));
    loadSample(dir);
  });
  $('samples').append(b);
}

function segmented(id, key, parse, rebuild) {
  $(id).addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $(id).querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    P[key] = parse(b.dataset.v);
    rebuild ? build(true) : applyView();
  });
}
segmented('mode', 'mode', Number, false);
segmented('surface', 'surface', String, false);

let timer = 0;
function bind(id, key, parse, rebuild, label) {
  const el = $(id);
  const show = () => { if (label) $(label[0]).textContent = label[1](P[key]); };
  el.addEventListener(el.type === 'range' ? 'input' : 'change', () => {
    P[key] = el.type === 'checkbox' ? el.checked : parse(el.value);
    show();
    if (!rebuild) return applyView();
    clearTimeout(timer); timer = setTimeout(() => build(true), 60);
  });
  show();
}
bind('detail', 'detail', Number, true);
bind('psize', 'psize', Number, false);
bind('isolate', 'isolate', null, false);
bind('encoding', 'encoding', String, true);
bind('range', 'range', Number, true, ['rangeV', v => `1 : ${v}`]);
bind('curve', 'curve', String, true);
bind('fov', 'fov', Number, true, ['fovV', v => `${v}°`]);
bind('edge', 'edge', Number, true, ['edgeV', v => `${Math.round(v * 100)}%`]);
bind('smooth', 'smooth', Number, true);
bind('sky', 'sky', String, true);
bind('refine', 'refine', Number, true);
bind('showFg', 'showFg', null, false);
bind('shiftFix', 'shiftFix', null, true);
bind('relight', 'relight', Number, false);
bind('langle', 'langle', Number, false);
bind('sun', 'sun', Number, false);
bind('shadow', 'shadow', Number, false);
bind('spec', 'spec', Number, false);
$('sway').addEventListener('change', e => { P.sway = e.target.checked; });
$('reset').addEventListener('click', resetView);

// ---------- GLB export ----------
// Writes the surfaces currently shown as one binary glTF: positions in the
// scene's own units (metres for Nano Banana 3 depth), normals, and the picture
// as vertex colours on an unlit material, so it opens looking like the photo.
// Lights, balls and paint are not part of it.
async function exportGlb() {
  const shown = layers.filter(l => l.role !== 'fg' || P.showFg);
  if (!shown.length) return;
  const btn = $('exportGlb'), label = btn.textContent;
  btn.disabled = true; btn.textContent = 'Exporting…';
  try {
    const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
    const root = new THREE.Group(); root.name = 'scene';
    const mat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    const toLinear = new Float32Array(256);
    for (let i = 0; i < 256; i++) { const c = i / 255; toLinear[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
    for (const l of shown) {
      const src = l.surface.geometry, g = new THREE.BufferGeometry();
      g.setAttribute('position', src.attributes.position);
      g.setAttribute('normal', src.attributes.aNormal);
      const c8 = src.attributes.aColor.array, col = new Float32Array(c8.length); // glTF vertex colours are linear
      for (let i = 0; i < c8.length; i++) col[i] = toLinear[c8[i]];
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.setIndex(src.index);
      const mesh = new THREE.Mesh(g, mat);
      mesh.name = l.role === 'bg' ? 'background' : l.role === 'fg' ? 'foreground' : 'surface';
      root.add(mesh);
    }
    const glb = await new GLTFExporter().parseAsync(root, { binary: true });
    const url = URL.createObjectURL(new Blob([glb], { type: 'model/gltf-binary' }));
    const a = document.createElement('a');
    const from = maps.color && maps.color.url ? maps.color.url.match(/samples\/([^/]+)\//) : null;
    a.href = url; a.download = `${from ? from[1] : 'scene'}.glb`;
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (e) {
    console.error(e); alert('Export failed: ' + e.message);
  }
  btn.disabled = false; btn.textContent = label;
}
$('exportGlb').addEventListener('click', exportGlb);

drawSlots();
drawLights();
resize();
requestAnimationFrame(frame);
document.querySelector('#samples button').click();
