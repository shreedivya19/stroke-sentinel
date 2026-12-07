import { scanFace, aggregate, MIN_FRAMES } from './face.js';
const $ = s => document.querySelector(s), app = $('#app');
const DISC = 'Screening aid, not a diagnosis. For sudden face drooping, arm weakness or slurred speech, call your local emergency number immediately.';
let cfg, token = null, devUser = null, fbAuth = null;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const disc = t => `<p class="disclaimer" role="note"><b>⚠ ${esc(t || DISC)}</b></p>`;
const wait = ms => new Promise(r => setTimeout(r, ms));

// theme
$('#theme').onclick = () => { const r = document.documentElement, dark = getComputedStyle(r).getPropertyValue('--bg').trim() === '#0d1117'; r.dataset.theme = dark ? 'light' : 'dark'; localStorage.theme = r.dataset.theme; };
if (localStorage.theme) document.documentElement.dataset.theme = localStorage.theme;

// api
async function api(path, opts = {}) {
  const h = { ...(opts.headers || {}) };
  if (devUser) h['X-Dev-User'] = devUser; else if (fbAuth?.currentUser) h.Authorization = 'Bearer ' + await fbAuth.currentUser.getIdToken();
  let r; try { r = await fetch(path, { ...opts, headers: h }); } catch { throw new Error('Cannot reach the server. Check your connection.'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(j.error || 'Server error. Please try again.'), { status: r.status });
  return j;
}
const post = (p, body) => api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const postForm = (p, fd) => api(p, { method: 'POST', body: fd });

// ---------- auth ----------
async function boot() {
  cfg = await (await fetch('/api/config')).json();
  if (cfg.firebase) {
    const { initializeApp } = await import('https://www.gstatic.com/firebasejs/10.12.2/firebase-app.js');
    const A = await import('https://www.gstatic.com/firebasejs/10.12.2/firebase-auth.js');
    fbAuth = A.getAuth(initializeApp(cfg.firebase));
    A.onAuthStateChanged(fbAuth, u => u ? home() : loginView(A));
  } else if (cfg.dev_auth) {
    devUser = localStorage.devUser;
    devUser ? home() : app.innerHTML = `<div class="card"><h2>Developer sign-in</h2><p class="mut">Firebase is not configured; using local dev auth.</p>
      <label for="u">Pick a username</label><input id="u" value="demo"><button id="go">Continue</button></div>`,
      $('#go') && ($('#go').onclick = () => { localStorage.devUser = devUser = $('#u').value.trim() || 'demo'; home(); });
  } else app.innerHTML = '<div class="err">Authentication is not configured on the server.</div>';
}
function loginView(A) {
  app.innerHTML = `<div class="card"><h2>Welcome</h2><p>Sign in to keep your own private baseline and history.</p><button id="g">Sign in with Google</button><div id="e"></div></div>`;
  $('#g').onclick = () => A.signInWithPopup(fbAuth, new A.GoogleAuthProvider()).catch(e => $('#e').innerHTML = `<div class="err">${esc(e.message)}</div>`);
}
const signOut = async () => { if (fbAuth) await fbAuth.signOut(); else { localStorage.removeItem('devUser'); location.reload(); } };

// ---------- home / dashboard ----------
async function home(msg) {
  let h;
  try { h = await api('/api/history'); } catch (e) { return app.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
  const done = h.sessions, n = done.length;
  const cells = Array.from({ length: h.total }, (_, i) => { const s = done.find(x => x.idx === i + 1);
    const cls = s ? (s.level || 'base') : ''; return `<div class="day ${cls}" title="Day ${i + 1}${s?.level ? ': ' + s.level : ''}">${i + 1}</div>`; }).join('');
  const scored = done.filter(s => s.score != null);
  app.innerHTML = `${msg ? `<div class="card">${esc(msg)}</div>` : ''}
  <div class="card"><h2>Your 21-day programme</h2><div class="bar"><i style="width:${n / h.total * 100}%"></i></div>
   <p>${n} of ${h.total} check-ins done. ${n < h.baseline_sessions ? `Sessions 1–${h.baseline_sessions} build your personal baseline — no score yet.` : 'Each session is compared with your own baseline.'}</p>
   <div class="days" role="list">${cells}</div><p class="mut">Blue = baseline · green/amber/red = Stable/Watch/Alert</p>
   <button id="start" ${n >= h.total ? 'disabled' : ''}>Start today's check-in</button></div>
  ${scored.length > 1 ? `<div class="card"><h2>Risk trend</h2>${trend(scored)}</div>` : ''}
  <div class="card"><button class="ghost" id="exp">Export my data (JSON)</button><button class="danger" id="del">Delete all my data</button><button class="ghost" id="out">Sign out</button></div>${disc(h.disclaimer)}`;
  $('#start').onclick = startFlow; $('#out').onclick = signOut;
  $('#exp').onclick = async () => { const j = await api('/api/export'); const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(j, null, 2)], { type: 'application/json' })); a.download = 'stroke-sentinel-export.json'; a.click(); };
  $('#del').onclick = async () => { if (confirm('Permanently delete ALL your sessions and baseline? This cannot be undone.')) { await api('/api/data', { method: 'DELETE' }); home('Your data was deleted.'); } };
}
function trend(s) {
  const W = 600, H = 200, x = i => 30 + i * (W - 50) / Math.max(1, s.length - 1), y = v => H - 20 - v / 100 * (H - 40);
  const pts = s.map((p, i) => `${x(i)},${y(p.score)}`).join(' ');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Risk score by session">
   <rect x="30" y="${y(25)}" width="${W - 50}" height="${y(0) - y(25)}" fill="var(--grn)" opacity=".15"/><rect x="30" y="${y(50)}" width="${W - 50}" height="${y(25) - y(50)}" fill="var(--amb)" opacity=".15"/>
   <rect x="30" y="${y(100)}" width="${W - 50}" height="${y(50) - y(100)}" fill="var(--red)" opacity=".12"/>
   <polyline points="${pts}" fill="none" stroke="var(--pri)" stroke-width="3"/>${s.map((p, i) => `<circle cx="${x(i)}" cy="${y(p.score)}" r="5" fill="var(--pri)"/><text x="${x(i)}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--mut)">${p.idx}</text>`).join('')}
   <text x="2" y="${y(25) + 4}" font-size="11" fill="var(--mut)">25</text><text x="2" y="${y(50) + 4}" font-size="11" fill="var(--mut)">50</text></svg>`;
}

// ---------- flow ----------
let session, state;
async function startFlow() {
  try {
    try { session = (await post('/api/session', {})).session; }
    catch (e) { if (e.status === 403) return consentView(); throw e; }
    state = {}; taskFace();
  } catch (e) { home(); app.insertAdjacentHTML('afterbegin', `<div class="err">${esc(e.message)}</div>`); }
}
function consentView() {
  app.innerHTML = `<div class="card"><h2>Before we start</h2><ul><li>Your <b>video never leaves this device</b> — only numbers derived from face landmarks are sent.</li>
  <li>Your voice is uploaded, analysed, and the audio is <b>deleted immediately</b>. We keep numeric features and transcripts.</li>
  <li>You can export or delete everything at any time.</li><li>This is a <b>screening aid, not a diagnosis</b>.</li></ul>${disc()}
  <label><input type="checkbox" id="c" style="width:auto"> I understand and consent.</label><button id="ok" disabled>Continue</button></div>`;
  $('#c').onchange = e => $('#ok').disabled = !e.target.checked;
  $('#ok').onclick = async () => { await post('/api/consent', {}); startFlow(); };
}
const stepHeader = (n, t) => `<div class="card"><span class="pill">Task ${n} of 3</span><h2>${t}</h2>`;
const errBox = m => `<div class="err" role="alert">${esc(m)}</div>`;

async function taskFace() {
  app.innerHTML = stepHeader(1, 'Face scan · 30 s') + `<p>Sit facing the camera in good light. Follow the prompts on screen.</p><video id="v" playsinline muted></video>
   <div class="cue" id="cue">Ready?</div><div class="timer" id="t">30</div><div id="e"></div><button id="go">Start camera & scan</button></div>`;
  $('#go').onclick = async () => {
    $('#go').disabled = true; $('#e').innerHTML = '';
    let stream; try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 } }); }
    catch { $('#e').innerHTML = errBox('Camera access was denied. Allow camera permission in your browser settings, then try again.'); $('#go').disabled = false; return; }
    const v = $('#v'); v.srcObject = stream; await v.play();
    const cues = ['Relax your face', 'Smile wide 😁', 'Raise your eyebrows 🤨', 'Show your teeth 😬', 'Relax your face'];
    let faceSeen = 0, ticks = 0;
    try {
      $('#cue').textContent = 'Loading face model…';
      const frames = await scanFace(v, 30, (has, t) => { ticks++; faceSeen += has; $('#t').textContent = Math.max(0, Math.ceil(30 - t));
        $('#cue').textContent = has ? cues[Math.min(cues.length - 1, Math.floor(t / 6.5))] : '⚠ No face found — look at the camera'; });
      const agg = aggregate(frames);
      if (!agg.ok) throw Object.assign(new Error(`Only ${agg.usable} usable frames (need ${MIN_FRAMES}). Please retry with your face fully in view and better light.`), { retry: true });
      await post('/api/face', { session_id: session.id, features: agg.features, usable_frames: agg.usable, series: agg.series });
      stream.getTracks().forEach(t => t.stop()); taskSpeech();
    } catch (e) { stream.getTracks().forEach(t => t.stop()); $('#e').innerHTML = errBox(e.message); $('#go').disabled = false; $('#go').textContent = 'Retry scan'; }
  };
}

async function record(seconds, onTick) {
  let stream; try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch { throw new Error('MIC_DENIED'); }
  const mime = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/webm'].find(m => MediaRecorder.isTypeSupported(m));
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined), chunks = [];
  rec.ondataavailable = e => chunks.push(e.data); rec.start();
  const t0 = Date.now(); while (Date.now() - t0 < seconds * 1000) { onTick(seconds - (Date.now() - t0) / 1000); await wait(200); }
  await new Promise(r => { rec.onstop = r; rec.stop(); }); stream.getTracks().forEach(t => t.stop());
  return new Blob(chunks, { type: rec.mimeType });
}
function audioTask({ n, title, prompt, secs, url, next, typed }) {
  app.innerHTML = stepHeader(n, `${title} · ${secs} s`) + `<p>${prompt}</p><div class="timer" id="t">${secs}</div><div id="e"></div><button id="go">🎙 Start recording</button>
   ${typed ? `<details><summary>Can't speak? Type instead</summary><textarea id="tx" rows="3" placeholder="dog, cat, ..."></textarea><button class="ghost" id="send">Submit typed answer</button></details>` : ''}</div>`;
  const fail = (m) => { $('#e').innerHTML = errBox(m); $('#go').disabled = false; };
  $('#go').onclick = async () => {
    $('#go').disabled = true; $('#e').innerHTML = '';
    try {
      const blob = await record(secs, t => $('#t').textContent = Math.ceil(t));
      $('#t').textContent = '…'; $('#e').innerHTML = '<p>Analysing (first run can take a minute)…</p>';
      const fd = new FormData(); fd.append('session_id', session.id); fd.append('audio', blob, 'a.' + (blob.type.includes('mp4') ? 'mp4' : 'webm'));
      const r = await postForm(url, fd); next(r);
    } catch (e) { fail(e.message === 'MIC_DENIED' ? 'Microphone access was denied. Allow it in browser settings, or use the typed option.' : e.message); }
  };
  if (typed) $('#send').onclick = async () => { try { next(await post(url, { session_id: session.id, text: $('#tx').value })); } catch (e) { fail(e.message); } };
}
const taskSpeech = () => audioTask({ n: 2, title: 'Speech sample', prompt: 'Describe your morning routine in as much detail as you can.', secs: 45, url: '/api/speech', next: () => taskRecall() });
const taskRecall = () => audioTask({ n: 3, title: 'Word recall', prompt: 'Name as many <b>animals</b> as you can. Aim for 10!', secs: 30, url: '/api/recall', typed: true, next: showResult });

async function showResult() {
  app.innerHTML = '<div class="card">Calculating…</div>';
  let r; try { r = await post('/api/result', { session_id: session.id }); } catch (e) { return app.innerHTML = errBox(e.message) + '<button id="b">Back</button>', $('#b').onclick = () => home(); }
  if (r.phase === 'baseline') {
    app.innerHTML = `<div class="card"><h2>Check-in saved ✓</h2><p>Baseline session ${r.baseline_progress.done} of ${r.baseline_progress.of}. Scoring starts after session ${r.baseline_progress.of}.</p><button id="b">Back to dashboard</button></div>${disc(r.disclaimer)}`;
  } else {
    const top = r.explanation.top, mx = Math.max(...top.map(t => Math.abs(t.contribution)), 1e-9), f = v => Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2);
    app.innerHTML = `<div class="card"><h2>Today's result</h2><p style="font-size:2.6rem;font-weight:800;margin:0">${r.score} <span class="level ${r.level}">${r.level}</span></p>
     <p class="pill">Scorer: ${esc(r.scorer)}</p>${r.trained_model ? '' : '<p class="mut">⚠ No trained model is loaded. This score comes from a simple, unvalidated comparison against your own baseline.</p>'}</div>
     <div class="card"><h2>Why? (${esc(r.explanation.method)})</h2><p class="mut">Red pushes risk up, green pulls it down (points vs your baseline).</p>
     ${top.map(t => { const w = Math.abs(t.contribution) / mx * 50, pos = t.contribution >= 0;
       return `<div class="shap"><div class="l"><b>${esc(t.label)}</b> — today ${f(t.today)} · baseline ${f(t.baseline)} · <b style="color:var(--${pos ? 'red' : 'grn'})">${pos ? '+' : ''}${t.contribution.toFixed(1)}</b></div>
       <div class="track"><b></b><i style="background:var(--${pos ? 'red' : 'grn'});${pos ? `left:50%;width:${w}%` : `right:50%;width:${w}%`}"></i></div></div>`; }).join('')}</div>${disc(r.disclaimer)}<button id="b">Back to dashboard</button>`;
  }
  $('#b').onclick = () => home();
}
boot();
