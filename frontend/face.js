// Face maths (mirror of backend/features/face.py) + MediaPipe wiring. Only landmark-derived numbers leave the device.
export const IDX = { EYE_R: [33,160,158,133,153,144], EYE_L: [362,385,387,263,373,380], TOP: 10, BOTTOM: 152,
  MOUTH_R: 61, MOUTH_L: 291, EO_R: 33, EO_L: 263 };
export const SYM_PAIRS = [[33,263],[133,362],[61,291],[46,276],[105,334],[234,454],[172,397],[70,300]];
const d2 = (a, b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
const distToLine = (p, a, b) => { const n = d2(a,b); return n < 1e-9 ? 0 : Math.abs((b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])) / n; };

export function ear(lm, idx) {
  const [p1,p2,p3,p4,p5,p6] = idx.map(i => lm[i]); const h = d2(p1,p4);
  return h < 1e-9 ? 0 : (d2(p2,p6) + d2(p3,p5)) / (2*h);
}
export function symmetry(lm) {
  const a = lm[IDX.TOP], b = lm[IDX.BOTTOM], v = [];
  for (const [r,l] of SYM_PAIRS) { const dr = distToLine(lm[r],a,b), dl = distToLine(lm[l],a,b); if (dr+dl > 1e-9) v.push(Math.abs(dr-dl)/(dr+dl)); }
  return v.length ? v.reduce((s,x)=>s+x,0)/v.length : NaN;
}
export function mouthAngle(lm) {
  const m = [lm[IDX.MOUTH_L][0]-lm[IDX.MOUTH_R][0], lm[IDX.MOUTH_L][1]-lm[IDX.MOUTH_R][1]];
  const e = [lm[IDX.EO_L][0]-lm[IDX.EO_R][0], lm[IDX.EO_L][1]-lm[IDX.EO_R][1]];
  let a = (Math.atan2(m[1],m[0]) - Math.atan2(e[1],e[0])) * 180/Math.PI;
  return ((a + 180) % 360 + 360) % 360 - 180;
}
export function frameFeatures(lm) {
  const er = ear(lm, IDX.EYE_R), el = ear(lm, IDX.EYE_L);
  return { symmetry_index: symmetry(lm), ear_right: er, ear_left: el, ear_mean: (er+el)/2,
           ear_asymmetry: Math.abs(er-el)/Math.max(er+el,1e-9), mouth_angle: mouthAngle(lm) };
}
export const MIN_FRAMES = 20;
export function aggregate(frames) {
  const ok = frames.filter(f => f && Object.values(f).every(Number.isFinite));
  if (ok.length < MIN_FRAMES) return { ok: false, usable: ok.length };
  const mean = k => ok.reduce((s,f)=>s+f[k],0)/ok.length;
  const features = { symmetry_index: mean('symmetry_index'), ear_right: mean('ear_right'), ear_left: mean('ear_left'),
    ear_mean: mean('ear_mean'), ear_asymmetry: mean('ear_asymmetry'), mouth_angle: mean('mouth_angle'),
    mouth_angle_abs: ok.reduce((s,f)=>s+Math.abs(f.mouth_angle),0)/ok.length };
  const step = Math.max(1, Math.floor(ok.length / 150));
  const series = ok.filter((_,i)=>i%step===0).slice(0,150).map(f => [f.symmetry_index, f.ear_mean, f.ear_asymmetry, Math.abs(f.mouth_angle)]);
  return { ok: true, usable: ok.length, features, series };
}

const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
let landmarker;
export async function loadLandmarker() {
  if (landmarker) return landmarker;
  const { FaceLandmarker, FilesetResolver } = await import(MP);
  const fs = await FilesetResolver.forVisionTasks(MP + '/wasm');
  landmarker = await FaceLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: MODEL }, runningMode: 'VIDEO', numFaces: 1 });
  return landmarker;
}
/** Runs ~10 fps for `seconds`; calls onFrame(hasFace) and returns per-frame features (null when no face). */
export async function scanFace(video, seconds, onTick, signal) {
  const lmk = await loadLandmarker(), frames = [], start = performance.now(); let last = 0;
  while (performance.now() - start < seconds * 1000 && !signal?.aborted) {
    const t = performance.now();
    if (t - last >= 100 && video.readyState >= 2) {
      last = t;
      const res = lmk.detectForVideo(video, t), face = res.faceLandmarks?.[0];
      if (face) { const w = video.videoWidth, h = video.videoHeight; frames.push(frameFeatures(face.map(p => [p.x*w, p.y*h]))); }
      else frames.push(null);
      onTick(!!face, (t - start) / 1000);
    }
    await new Promise(r => requestAnimationFrame(r));
  }
  return frames;
}
