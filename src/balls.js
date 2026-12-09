// Basketballs, glowing balls and paintballs that fly around the reconstructed scene.
// The scene's collision shape is the depth map itself, as seen from the
// original camera (at the origin, looking down -Z): to test a ball we project
// it back into the photo, read the surface under it, and treat each nearby
// pixel as a small tangent plane.
import * as THREE from 'three';

const MAX_BALLS = 32;
const RESTITUTION = 0.72;   // how much speed survives a bounce
const STEP = 1 / 120;

function ballTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#d9631e'; g.fillRect(0, 0, 512, 256);
  // pebbled grain
  for (let i = 0; i < 5000; i++) {
    g.fillStyle = `rgba(${Math.random() < 0.5 ? '0,0,0' : '255,190,120'},${0.05 + Math.random() * 0.08})`;
    g.fillRect(Math.random() * 512, Math.random() * 256, 2, 2);
  }
  g.strokeStyle = '#1a120c'; g.lineWidth = 5;
  const line = pts => { g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); };
  line([[0, 128], [512, 128]]);                         // equator
  for (const x of [0, 256, 512]) line([[x, 0], [x, 256]]); // one great circle through the poles
  for (const s of [-1, 1]) {                            // the two curved side seams
    const pts = [];
    for (let i = 0; i <= 64; i++) { const t = i / 64; pts.push([(s > 0 ? 384 : 128) + Math.sin(t * Math.PI) * 60 * s, t * 256]); }
    line(pts);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function haloTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.25, 'rgba(255,255,255,0.45)');
  gr.addColorStop(0.6, 'rgba(255,255,255,0.1)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

export function hsl(h, s, l) {
  const f = n => { const k = (n + h * 12) % 12; return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [f(0), f(8), f(4)];
}

export function createBalls(scene, { onPaint } = {}) {
  const balls = [];
  let surf = null; // {z, W, H, f, unit}
  let acc = 0;

  // the scene's own shader ignores three's lights, so these only shade the balls
  const hemi = new THREE.HemisphereLight(0xffffff, 0x443322, 1.6); scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(0.4, 1, 0.6); scene.add(sun);
  const halo = haloTexture();
  const vin = new THREE.Vector3();
  const geo = new THREE.SphereGeometry(1, 32, 20);
  const mat = new THREE.MeshStandardMaterial({ map: ballTexture(), roughness: 0.75, metalness: 0 });

  const S = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3(), n = new THREE.Vector3();
  const best = new THREE.Vector3(), d = new THREE.Vector3(), vt = new THREE.Vector3(), axis = new THREE.Vector3();

  const depthAt = (x, y) => (x < 0 || y < 0 || x >= surf.W || y >= surf.H) ? 0 : surf.z[y * surf.W + x];
  const unproject = (x, y, z, out) => out.set((x + 0.5 - surf.W / 2) / surf.f * z, -(y + 0.5 - surf.H / 2) / surf.f * z, -z);

  // surface normal at a pixel, from the depth surface itself, facing the camera
  function normalAt(x, y, z) {
    const s = 2;
    const zl = depthAt(x - s, y), zr = depthAt(x + s, y), zu = depthAt(x, y - s), zd = depthAt(x, y + s);
    const ok = v => v > 0 && Math.abs(v - z) < 0.25 * z;
    if (ok(zl) && ok(zr) && ok(zu) && ok(zd)) {
      unproject(x + s, y, zr, A).sub(unproject(x - s, y, zl, B));
      const ax = A.x, ay = A.y, az = A.z;
      unproject(x, y + s, zd, A).sub(unproject(x, y - s, zu, B));
      n.set(ay * A.z - az * A.y, az * A.x - ax * A.z, ax * A.y - ay * A.x);
      if (n.lengthSq() > 1e-12) { n.normalize(); if (n.dot(S) > 0) n.negate(); return; }
    }
    n.copy(S).negate().normalize(); // edge of something: just push back toward the camera
  }

  function collide(b) {
    const P = b.mesh.position, r = b.r, zs = -P.z;
    if (zs < 0.05) return false;
    const px = P.x / zs * surf.f + surf.W / 2, py = -P.y / zs * surf.f + surf.H / 2;
    const rp = Math.min(60, r / zs * surf.f), thick = Math.max(4 * r, 0.3 * surf.unit);
    let deepest = Infinity;
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) {
      const x = Math.round(px + i * rp * 0.5), y = Math.round(py + j * rp * 0.5);
      const z = depthAt(x, y);
      if (z <= 0) continue;
      unproject(x, y, z, S);
      normalAt(x, y, z);
      d.copy(P).sub(S);
      const pd = d.dot(n);                       // height of the ball's centre above this little plane
      if (pd >= r || pd < -thick) continue;
      if (d.addScaledVector(n, -pd).lengthSq() > 2.2 * r * r) continue; // plane patch is not under the ball
      if (pd < deepest) { deepest = pd; best.copy(n); }
    }
    if (deepest === Infinity) return false;
    P.addScaledVector(best, r - deepest);        // push out of the surface
    const vn = b.v.dot(best);
    if (vn < 0) {
      const e = vn > -0.6 * surf.unit ? 0 : RESTITUTION; // slow contacts settle instead of buzzing
      b.v.addScaledVector(best, -(1 + e) * vn);
    }
    vt.copy(b.v).addScaledVector(best, -b.v.dot(best));
    b.v.addScaledVector(vt, -0.015);             // rolling friction
    // roll: spin axis is perpendicular to the surface normal and the travel direction
    axis.crossVectors(best, vt);
    b.w.copy(axis).multiplyScalar(1 / r);
    return true;
  }

  // invisible limits around the photographed part of the scene
  function plane(b, nx, ny, nz, over) {
    if (over <= 0) return false;
    best.set(nx, ny, nz);
    b.mesh.position.addScaledVector(best, over);
    const vn = b.v.dot(best);
    if (vn < 0) b.v.addScaledVector(best, -(1 + (vn > -0.6 * surf.unit ? 0 : RESTITUTION)) * vn);
    vt.copy(b.v).addScaledVector(best, -b.v.dot(best));
    b.v.addScaledVector(vt, -0.015);
    b.w.crossVectors(best, vt).multiplyScalar(1 / b.r);
    return true;
  }
  function fence(b) {
    const P = b.mesh.position, r = b.r;
    let hit = plane(b, 0, 1, 0, surf.floor + r - P.y);
    plane(b, 1, 0, 0, surf.xMin + r - P.x);
    plane(b, -1, 0, 0, P.x - (surf.xMax - r));
    // near limit: where the photo's coverage starts. One-way, so throws from the camera pass through
    if (b.v.z > 0) plane(b, 0, 0, -1, P.z - (-surf.zNear - r));
    return hit;
  }

  function stepOnce(dt) {
    const g = 9.81 * surf.unit;
    for (const b of balls) {
      if (b.asleep) continue;
      b.v.y -= g * dt;
      b.mesh.position.addScaledVector(b.v, dt);
      if (b.kind === 'paint') {
        // a paintball bursts on the first thing it touches
        const P = b.mesh.position;
        vin.copy(b.v);
        if (collide(b)) { if (onPaint) onPaint(P.clone().addScaledVector(best, -b.r), best.clone(), b.rgb, vin, surf.unit); b.dead = true; }
        else if (P.y < surf.floor || P.x < surf.xMin || P.x > surf.xMax) b.dead = true;
        b.age += dt; if (b.age > 6) b.dead = true;
        continue;
      }
      let hit = collide(b);
      hit = fence(b) || hit;
      const wl = b.w.length();
      if (wl > 1e-4) b.mesh.rotateOnWorldAxis(axis.copy(b.w).multiplyScalar(1 / wl), wl * dt);
      b.still = hit && b.v.lengthSq() < 0.01 * surf.unit * surf.unit ? b.still + dt : 0;
      if (b.still > 0.6) { b.asleep = true; b.v.set(0, 0, 0); b.w.set(0, 0, 0); }
      b.age += dt;
    }
    // ball against ball
    for (let i = 0; i < balls.length; i++) for (let j = i + 1; j < balls.length; j++) {
      const a = balls[i], c = balls[j];
      if (a.kind === 'paint' || c.kind === 'paint') continue;
      d.copy(c.mesh.position).sub(a.mesh.position);
      const dist = d.length(), min = a.r + c.r;
      if (dist >= min || dist < 1e-6) continue;
      d.multiplyScalar(1 / dist);
      const push = (min - dist) / 2;
      a.mesh.position.addScaledVector(d, -push); c.mesh.position.addScaledVector(d, push);
      const rel = c.v.dot(d) - a.v.dot(d);
      if (rel < 0) { a.v.addScaledVector(d, rel * 0.9); c.v.addScaledVector(d, -rel * 0.9); a.asleep = c.asleep = false; a.still = c.still = 0; }
    }
    // lost balls: fell out of the world or flew off
    for (let i = balls.length - 1; i >= 0; i--) {
      const b = balls[i], lim = 400 * surf.unit;
      if (b.dead || b.mesh.position.lengthSq() > lim * lim || b.age > 120) remove(i);
    }
  }

  function remove(i) {
    const b = balls[i];
    scene.remove(b.mesh);
    if (b.own) b.own.forEach(m => m.dispose());
    balls.splice(i, 1);
  }

  return {
    get count() { return balls.length; },
    // ball centres and radii for the scene shader's shadows
    fill(out) {
      let k = 0;
      for (const b of balls) { if (b.kind === 'paint' || k >= out.length) continue; const p = b.mesh.position; out[k++].set(p.x, p.y, p.z, b.r); }
      return k;
    },
    // the newest glowing balls, as lights for the scene shader
    fillGlow(pos, col) {
      let k = 0;
      for (let i = balls.length - 1; i >= 0 && k < pos.length; i--) {
        const b = balls[i]; if (b.kind !== 'glow') continue;
        pos[k].copy(b.mesh.position); col[k].set(b.rgb[0], b.rgb[1], b.rgb[2]); k++;
      }
      return k;
    },
    get glowCount() { return balls.filter(b => b.kind === 'glow').length; },
    get unit() { return surf ? surf.unit : 1; },
    // how bright the room is, so basketballs go dark with it
    setAmbient(k) { hemi.intensity = 1.6 * k; sun.intensity = 1.4 * k; },
    debug() { return balls.map(b => ({ p: b.mesh.position.toArray().map(v => +v.toFixed(2)), v: b.v.toArray().map(v => +v.toFixed(2)), asleep: b.asleep })); },
    setSurface(s) {
      surf = s;
      // The photo only covers what the camera saw. Fence the rest in with an
      // invisible floor at the scene's lowest level, side walls at its widest
      // extent, and a wall just behind the camera, so balls stay in play.
      const xs = [], ys = [], zsAll = [];
      for (let y = 0; y < s.H; y += 6) for (let x = 0; x < s.W; x += 6) {
        const z = s.z[y * s.W + x];
        if (z <= 0) continue;
        xs.push((x + 0.5 - s.W / 2) / s.f * z); ys.push(-(y + 0.5 - s.H / 2) / s.f * z); zsAll.push(z);
      }
      xs.sort((a, b) => a - b); ys.sort((a, b) => a - b); zsAll.sort((a, b) => a - b);
      const q = (a, f) => a.length ? a[Math.floor((a.length - 1) * f)] : 0;
      surf.floor = q(ys, 0.01); surf.xMin = q(xs, 0.01); surf.xMax = q(xs, 0.99); surf.zNear = q(zsAll, 0.03) * 1.1; // just inside the photographed floor, so balls and their shadows stay on it
      for (const b of balls) { b.asleep = false; b.still = 0; }
    },
    clear() { while (balls.length) remove(balls.length - 1); },
    throwBall(origin, dir, kind = 'basket') {
      if (!surf) return;
      const solid = balls.filter(b => b.kind !== 'paint');
      if (kind !== 'paint' && solid.length >= MAX_BALLS) remove(balls.indexOf(solid[0]));
      const u = surf.unit;
      const r = (kind === 'paint' ? 0.045 : kind === 'glow' ? 0.1 : 0.15) * u;
      let mesh, rgb = null, own = null;
      if (kind === 'basket') mesh = new THREE.Mesh(geo, mat);
      else {
        rgb = hsl(Math.random(), 1, kind === 'glow' ? 0.6 : 0.5);
        const c = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
        const m = new THREE.MeshBasicMaterial({ color: kind === 'glow' ? c.clone().lerp(new THREE.Color(1, 1, 1), 0.45) : c });
        mesh = new THREE.Mesh(geo, m); own = [m];
        if (kind === 'glow') {
          const sm = new THREE.SpriteMaterial({ map: halo, color: c, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true });
          const sp = new THREE.Sprite(sm); sp.scale.setScalar(7); mesh.add(sp); own.push(sm);
        }
      }
      mesh.scale.setScalar(r);
      mesh.position.copy(origin).addScaledVector(dir, 0.35 * u);
      mesh.rotation.set(Math.random() * 6, Math.random() * 6, 0);
      scene.add(mesh);
      const v = dir.clone().multiplyScalar((kind === 'paint' ? 17 : 8.5) * u); v.y += (kind === 'paint' ? 0.9 : 1.8) * u;
      balls.push({ mesh, v, w: new THREE.Vector3((Math.random() - 0.5) * 8, 0, (Math.random() - 0.5) * 8), r, still: 0, asleep: false, age: 0, kind, rgb, own });
    },
    step(dt) {
      if (!surf || !balls.length) return;
      acc = Math.min(acc + dt, 0.05);
      while (acc >= STEP) { stepOnce(STEP); acc -= STEP; }
    },
  };
}
