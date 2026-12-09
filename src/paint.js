// Paint: splats that stay on the scene's surfaces (drawn by the scene shader)
// and a short burst of flying droplets at each impact.
import * as THREE from 'three';

const MAX_SPLATS = 48;
const PARTICLES = 1200;
const PER_HIT = 44;

function dotTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 32;
  const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.beginPath(); g.arc(16, 16, 14, 0, 7); g.fill();
  return new THREE.CanvasTexture(c);
}

export function createPaint(scene, uniforms) {
  const splats = [];
  const pos = new Float32Array(PARTICLES * 3).fill(1e6), col = new Float32Array(PARTICLES * 3);
  const vel = new Float32Array(PARTICLES * 3), life = new Float32Array(PARTICLES);
  let next = 0, alive = 0;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const mat = new THREE.PointsMaterial({ size: 0.05, map: dotTexture(), alphaTest: 0.5, vertexColors: true, sizeAttenuation: true });
  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  scene.add(points);
  const tmp = new THREE.Color(), t = new THREE.Vector3(), refl = new THREE.Vector3();

  function sync() {
    uniforms.uSplatCount.value = splats.length;
    splats.forEach((s, i) => {
      uniforms.uSplatPR.value[i].set(s.p.x, s.p.y, s.p.z, s.r);
      uniforms.uSplatCS.value[i].set(s.rgb[0], s.rgb[1], s.rgb[2], s.seed);
      uniforms.uSplatNB.value[i].set(s.n.x, s.n.y, s.n.z, s.t);
    });
  }

  return {
    get count() { return splats.length; },
    // point and normal of the impact, rgb in 0..1 (sRGB), incoming velocity, scene unit, clock time
    add(p, n, rgb, vIn, unit, time) {
      if (splats.length >= MAX_SPLATS) splats.shift();
      splats.push({ p: p.clone(), n: n.clone(), rgb, r: (0.2 + Math.random() * 0.14) * unit, seed: Math.random(), t: time });
      sync();
      // droplets: mostly sideways along the surface, some back along the bounce
      refl.copy(vIn).addScaledVector(n, -2 * vIn.dot(n)).normalize();
      mat.size = 0.045 * unit;
      tmp.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
      for (let k = 0; k < PER_HIT; k++) {
        const i = next; next = (next + 1) % PARTICLES;
        t.set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5);
        t.addScaledVector(n, -t.dot(n)).normalize();
        const side = (0.6 + 3.4 * Math.random() ** 1.5) * unit, out = (0.5 + 2.6 * Math.random()) * unit, back = 1.4 * Math.random() * unit;
        vel[i * 3] = t.x * side + n.x * out + refl.x * back;
        vel[i * 3 + 1] = t.y * side + n.y * out + refl.y * back;
        vel[i * 3 + 2] = t.z * side + n.z * out + refl.z * back;
        pos[i * 3] = p.x + n.x * 0.02 * unit; pos[i * 3 + 1] = p.y + n.y * 0.02 * unit; pos[i * 3 + 2] = p.z + n.z * 0.02 * unit;
        const shade = 0.75 + 0.5 * Math.random();
        col[i * 3] = tmp.r * shade; col[i * 3 + 1] = tmp.g * shade; col[i * 3 + 2] = tmp.b * shade;
        life[i] = 0.25 + 0.5 * Math.random();
      }
      alive = PARTICLES;
      geo.attributes.color.needsUpdate = true;
    },
    step(dt, unit) {
      if (!alive) return;
      alive = 0;
      const g = 9.81 * unit * dt;
      for (let i = 0; i < PARTICLES; i++) {
        if (life[i] <= 0) continue;
        life[i] -= dt;
        if (life[i] <= 0) { pos[i * 3] = pos[i * 3 + 1] = pos[i * 3 + 2] = 1e6; continue; }
        vel[i * 3 + 1] -= g;
        pos[i * 3] += vel[i * 3] * dt; pos[i * 3 + 1] += vel[i * 3 + 1] * dt; pos[i * 3 + 2] += vel[i * 3 + 2] * dt;
        alive++;
      }
      geo.attributes.position.needsUpdate = true;
    },
    clear() {
      splats.length = 0; sync();
      life.fill(0); pos.fill(1e6); alive = 0;
      geo.attributes.position.needsUpdate = true;
    },
  };
}
