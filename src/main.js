import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { TYPES, loadImage, rasterize, classify, decodeDepth, smoothDepth, normalGradients, findBreaks, refineWithNormals, fitBackground, NORMAL_X, wToMetres, metresToW, estimateShift } from './maps.js';

const $ = id => document.getElementById(id);
const SAMPLES = {
  'Kyoto alley': 'alley', 'Library': 'library', 'Greenhouse': 'greenhouse', 'Spaceship': 'spaceship',
  'Souk': 'souk', 'Attic studio': 'attic',
  'Ice cave': 'icecave', 'Wine cellar': 'cellar', 'Yurt': 'yurt', 'Observatory': 'observatory', 'Round cottage': 'cottage',
};
const LABEL = { color: 'Color', depth: 'Depth', normals: 'Normals', segments: 'Segments',
  background: 'Background', bgdepth: 'Background depth' };

// ---------- state ----------
const maps = { color: null, depth: null, normals: null, segments: null, background: null, bgdepth: null }; // {img, url}
const P = {
  mode: 0, surface: 'mesh', detail: 1024, psize: 1.6, isolate: false, sway: true,
  encoding: 'auto', range: 25, curve: 'log', fov: 60, edge: 0.08, smooth: 2, sky: 'backdrop',
  relight: 0, langle: 40, sun: 1, shadow: 0.7, spec: 0.35, refine: 0.7, showFg: true, shiftFix: true,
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
    varying vec3 vBase; varying vec3 vN; varying vec3 vPos; varying float vHide; varying float vLit;

    // March from the surface towards the light. Each step is projected back into the
    // original photo; if the depth map says something sits in front of that step
    // (within a plausible thickness), the light is blocked.
    float shadow(vec3 P, vec3 toLight, float jitter) {
      if (uShadow <= 0.0) return 1.0;
      float occ = 0.0;
      for (int i = 0; i < 24; i++) {
        float t = (float(i) + 0.6 + jitter) / 24.0;
        vec3 S = P + toLight * t;
        float zs = -S.z;
        if (zs < 0.02) continue;
        vec2 uv = (vec2(S.x, -S.y) / zs * uF + uDSize * 0.5) / uDSize;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) continue;
        float d = texture2D(uDepth, uv).r;
        if (d <= 0.0) continue;
        float behind = zs - d;
        float lo = 0.025 * d, hi = 0.10 * d + 0.25;
        if (behind > lo && behind < hi) occ = max(occ, smoothstep(lo, lo * 2.5, behind));
      }
      return 1.0 - uShadow * occ;
    }

    void main() {
      if (vHide > 0.01) discard;
      vec3 col = vBase;
      if (vLit > 0.5 && uRelight > 0.0) {
        vec3 n = normalize(vN);
        vec3 V = normalize(cameraPosition - vPos);
        float jit = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
        vec3 diff = vec3(0.3 - 0.18 * (1.0 - min(uSun, 1.0)));
        vec3 spec = vec3(0.0);
        if (uSun > 0.0) {
          float nd = max(dot(n, uLight), 0.0);
          float sh = nd > 0.0 ? shadow(vPos, uLight * uReach, jit) : 1.0;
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
          float sh = shadow(vPos, d, jit);
          diff += uLCol[i] * nd * att * sh;
          spec += uLCol[i] * att * sh * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
        }
        col = mix(vBase, vBase * diff + spec * uSpec, uRelight);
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

// ---------- animation ----------
let swaying = true, swayT = 0, last = performance.now();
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
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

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

drawSlots();
drawLights();
resize();
requestAnimationFrame(frame);
document.querySelector('#samples button').click();
