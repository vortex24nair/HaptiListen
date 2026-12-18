// Haptilisten web client. The Python server does all classification and decides
// when to alert and which pattern to play; this file captures audio, shows
// results and runs navigator.vibrate().
'use strict';

const CATS = ['horn', 'siren', 'alarm'];
const NAMES = { horn: 'Car horn', siren: 'Siren', alarm: 'Alarm' };
const $ = (id) => document.getElementById(id);
const canVibrate = typeof navigator.vibrate === 'function';

const store = {
  get(k, d) { try { const v = localStorage.getItem('hl:' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('hl:' + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

const state = {
  patterns: null,
  ws: null,
  audio: null,       // { ctx, stream, node }
  listening: false,
  wakeLock: null,
  recorder: null,    // { chunks, sampleRate } while teaching
  settings: Object.assign(
    { sensitivity: 0.5, repeat_s: 8, enabled: CATS.slice(), vibrate: true, flash: true, wake: true },
    store.get('settings', {})),
  history: store.get('history', []),
};

// ---------- helpers ----------
function icon(cat, cls = 'icon') {
  return `<svg class="${cls}" aria-hidden="true"><use href="#i-${cat}"/></svg>`;
}

function stripHTML(pattern, scaleMs) {
  // Pulses become dashes, pauses become gaps; widths are proportional to time.
  const total = scaleMs || pattern.reduce((a, b) => a + b, 0);
  return '<div class="strip" role="img" aria-label="Vibration pattern">' + pattern.map((ms, i) =>
    `<i class="${i % 2 ? 'gap' : 'on'}" style="width:${(ms / total) * 100}%"></i>`).join('') + '</div>';
}

function playStrip(container, pattern) {
  // Light each dash while the motor is on, so sighted users see the rhythm too.
  const dashes = container.querySelectorAll('.strip i');
  let t = 0;
  pattern.forEach((ms, i) => {
    if (i % 2 === 0 && dashes[i]) {
      setTimeout(() => dashes[i].classList.add('lit'), t);
      setTimeout(() => dashes[i].classList.remove('lit'), t + ms);
    }
    t += ms;
  });
}

function vibrate(pattern) {
  if (canVibrate && state.settings.vibrate) navigator.vibrate(pattern);
}

function saveSettings() {
  store.set('settings', state.settings);
  if (state.ws && state.ws.readyState === 1) {
    state.ws.send(JSON.stringify({ type: 'settings', ...serverSettings() }));
  }
}
const serverSettings = () => ({
  sensitivity: state.settings.sensitivity, repeat_s: state.settings.repeat_s, enabled: state.settings.enabled,
});

function setConn(text, s) { const el = $('conn'); el.textContent = text; el.dataset.state = s; }

// ---------- tabs ----------
document.querySelectorAll('.tabs [role=tab]').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tabs [role=tab]').forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', on);
      $(t.getAttribute('aria-controls')).hidden = !on;
    });
  });
});

// ---------- listen lanes ----------
function renderLanes() {
  const maxTotal = Math.max(...CATS.map((c) => state.patterns.tactons[c].features.total_ms));
  $('lanes').innerHTML = CATS.map((c) => {
    const t = state.patterns.tactons[c];
    const on = state.settings.enabled.includes(c);
    return `<li class="lane ${on ? '' : 'off'}" data-cat="${c}">
      ${icon(c)}
      <div class="lane-name">${NAMES[c]}<small>${t.name}: ${t.feel.toLowerCase()}</small></div>
      <label class="toggle"><input type="checkbox" data-toggle="${c}" ${on ? 'checked' : ''}
        aria-label="Alert me for ${NAMES[c].toLowerCase()}"><span></span></label>
      ${stripHTML(t.pattern, maxTotal)}
      <div class="conf" aria-hidden="true"><span id="conf-${c}"></span></div>
    </li>`;
  }).join('');
  $('lanes').querySelectorAll('[data-toggle]').forEach((box) => box.addEventListener('change', () => {
    const c = box.dataset.toggle;
    state.settings.enabled = CATS.filter((x) => (x === c ? box.checked : state.settings.enabled.includes(x)));
    box.closest('.lane').classList.toggle('off', !box.checked);
    saveSettings();
  }));
}

// ---------- learn ----------
function renderLearn() {
  const maxTotal = Math.max(...CATS.map((c) => state.patterns.tactons[c].features.total_ms));
  $('learn-list').innerHTML = CATS.map((c) => {
    const t = state.patterns.tactons[c];
    return `<article class="pattern" data-cat="${c}">
      <div class="pattern-head"><h3>${NAMES[c]}</h3><span class="tname">${t.name}</span></div>
      ${stripHTML(t.pattern, maxTotal)}
      <p class="feel">${t.feel}. ${t.metaphor}.</p>
      <p class="why">${t.rationale}</p>
      <p class="src">Based on ${t.sources.join(', ')}</p>
      <button class="btn" type="button" data-feel="${c}">Feel it</button>
    </article>`;
  }).join('');
  $('learn-list').querySelectorAll('[data-feel]').forEach((b) => b.addEventListener('click', () => {
    const c = b.dataset.feel;
    const p = state.patterns.tactons[c].pattern;
    vibrate(p);
    playStrip(b.closest('.pattern'), p);
  }));
}

// ---------- quiz ----------
const quiz = { order: [], i: 0, trials: [], playedAt: 0, answered: true };

function shuffledRounds(n) {
  const rounds = [];
  for (let k = 0; k < n; k++) rounds.push(CATS[k % 3]);
  for (let k = rounds.length - 1; k > 0; k--) {
    const j = Math.floor(Math.random() * (k + 1));
    [rounds[k], rounds[j]] = [rounds[j], rounds[k]];
  }
  return rounds;
}

$('quiz-answers').innerHTML = CATS.map((c) =>
  `<button type="button" data-cat="${c}" data-answer="${c}" disabled>${icon(c, '')}${NAMES[c]}</button>`).join('');

$('quiz-start').addEventListener('click', () => {
  Object.assign(quiz, { order: shuffledRounds(12), i: 0, trials: [], answered: true });
  $('quiz-stage').hidden = false; $('quiz-result').hidden = true; $('quiz-start').hidden = true; $('quiz-intro').hidden = true;
  $('quiz-feedback').textContent = '';
  nextRound();
});

function nextRound() {
  $('quiz-count').textContent = `Round ${quiz.i + 1} of ${quiz.order.length}`;
  $('quiz-play').disabled = false;
  $('quiz-answers').querySelectorAll('button').forEach((b) => (b.disabled = true));
}

$('quiz-play').addEventListener('click', () => {
  vibrate(state.patterns.tactons[quiz.order[quiz.i]].pattern);
  if (!canVibrate) $('quiz-feedback').textContent = "This browser can't vibrate, so the test only works on an Android phone.";
  quiz.playedAt = performance.now();
  quiz.answered = false;
  $('quiz-answers').querySelectorAll('button').forEach((b) => (b.disabled = false));
});

$('quiz-answers').addEventListener('click', async (e) => {
  const b = e.target.closest('[data-answer]');
  if (!b || quiz.answered) return;
  quiz.answered = true;
  const played = quiz.order[quiz.i];
  quiz.trials.push({ played, answered: b.dataset.answer, rt_ms: Math.round(performance.now() - quiz.playedAt) });
  $('quiz-feedback').textContent = played === b.dataset.answer ? 'Correct' : `That was ${NAMES[played].toLowerCase()}`;
  quiz.i += 1;
  if (quiz.i < quiz.order.length) { nextRound(); return; }
  $('quiz-stage').hidden = true; $('quiz-start').hidden = false; $('quiz-start').textContent = 'Test again';
  try {
    const r = await fetch('/api/quiz', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trials: quiz.trials }) });
    showQuizResult(await r.json());
  } catch {
    $('quiz-result').hidden = false;
    $('quiz-result').textContent = "Couldn't reach the server to score this test.";
  }
});

function showQuizResult(r) {
  const labels = r.confusion.labels;
  const rows = r.confusion.matrix.map((row, i) => `<tr><th scope="row">${NAMES[labels[i]]}</th>` +
    row.map((v, j) => `<td class="${i === j ? 'hit' : ''}">${v}</td>`).join('') + '</tr>').join('');
  $('quiz-result').innerHTML = `
    <p class="score">${Math.round(r.accuracy * 100)}%</p>
    <p>${r.advice}</p>
    <table class="cm"><caption class="lede">Rows: pattern played. Columns: what you picked.</caption>
      <tr><th></th>${labels.map((l) => `<th scope="col">${NAMES[l]}</th>`).join('')}</tr>${rows}</table>
    ${r.median_rt_ms ? `<p class="lede">Typical answer time: ${(r.median_rt_ms / 1000).toFixed(1)} s</p>` : ''}`;
  $('quiz-result').hidden = false;
}

// ---------- history ----------
function renderHistory() {
  const list = state.history.slice().reverse();
  $('history').innerHTML = list.map((h) => `<li data-cat="${h.category}">${icon(h.category, '')}
      <div><div class="what">${h.subtype || NAMES[h.category]}</div>
      <div class="detail">${Math.round(h.confidence * 100)}% sure${h.trend === 'louder' ? ', getting louder' : ''}</div></div>
      <time datetime="${new Date(h.at).toISOString()}">${new Date(h.at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}</time>
    </li>`).join('');
  $('history-empty').hidden = list.length > 0;
  $('history-clear').hidden = list.length === 0;
}
$('history-clear').addEventListener('click', () => { state.history = []; store.set('history', []); renderHistory(); });

// ---------- alerts ----------
let alertTimer;
function showAlert(a) {
  vibrate(a.pattern);
  const el = $('alert');
  el.dataset.cat = a.category;
  $('alert-use').setAttribute('href', `#i-${a.category}`);
  $('alert-title').textContent = a.label;
  const bits = [];
  if (a.subtype && a.subtype !== a.label) bits.push(a.subtype);
  if (a.trend === 'louder') bits.push('getting louder');
  if (a.trend === 'quieter') bits.push('getting quieter');
  $('alert-sub').textContent = bits.length ? bits.join(', ').replace(/^./, (s) => s.toUpperCase()) : `${Math.round(a.confidence * 100)}% sure`;
  $('alert-strip').innerHTML = stripHTML(a.pattern);
  el.hidden = false;
  el.classList.remove('flash');
  if (state.settings.flash) { void el.offsetWidth; el.classList.add('flash'); }
  playStrip($('alert-strip'), a.pattern);
  $('alert-dismiss').focus();
  clearTimeout(alertTimer);
  alertTimer = setTimeout(() => (el.hidden = true), 7000);

  state.history.push({ category: a.category, subtype: a.subtype, confidence: a.confidence, trend: a.trend, at: Date.now() });
  state.history = state.history.slice(-200);
  store.set('history', state.history);
  renderHistory();
  $('last-alert').textContent = `Last alert: ${a.subtype || a.label} at ${new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`;
}
$('alert-dismiss').addEventListener('click', () => { $('alert').hidden = true; clearTimeout(alertTimer); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('alert').hidden = true; });

// ---------- audio + server ----------
async function startMic() {
  if (state.audio) return state.audio;
  if (!navigator.mediaDevices || !window.isSecureContext) {
    throw new Error('Microphone needs a secure page. Open this app over https:// or on localhost.');
  }
  // Turn off speech processing: noise suppression removes sirens and horns.
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.audioWorklet.addModule('pcm-worklet.js');
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, 'pcm-capture');
  const mute = ctx.createGain(); mute.gain.value = 0;
  src.connect(node); node.connect(mute); mute.connect(ctx.destination);
  node.port.onmessage = (e) => {
    const { pcm, rms } = e.data;
    if (state.listening && state.ws && state.ws.readyState === 1) state.ws.send(pcm);
    if (state.recorder) state.recorder.chunks.push(new Int16Array(pcm.slice ? pcm.slice(0) : pcm));
    const db = 20 * Math.log10(Math.max(rms, 1e-6));
    $('meter-fill').style.width = `${Math.max(0, Math.min(100, (db + 70) * 1.6))}%`;
  };
  state.audio = { ctx, stream, node };
  return state.audio;
}

function stopMic() {
  if (!state.audio) return;
  state.audio.stream.getTracks().forEach((t) => t.stop());
  state.audio.ctx.close();
  state.audio = null;
  $('meter-fill').style.width = '0';
}

function openSocket(sampleRate) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/listen`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => ws.send(JSON.stringify({ type: 'start', sampleRate, settings: serverSettings() }));
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === 'ready') { setConn(`Listening (${m.mode} model)`, 'on'); resolve(ws); }
      if (m.type === 'frame') CATS.forEach((c) => { $(`conf-${c}`).style.width = `${Math.round((m.probs[c] || 0) * 100)}%`; });
      if (m.type === 'alert') showAlert(m);
    };
    ws.onerror = () => reject(new Error("Couldn't connect to the Haptilisten server."));
    ws.onclose = () => {
      if (state.listening) { setConn('Connection lost. Reconnecting…', 'error'); setTimeout(reconnect, 1500); }
    };
    state.ws = ws;
  });
}

async function reconnect() {
  if (!state.listening || !state.audio) return;
  try { await openSocket(state.audio.ctx.sampleRate); } catch { setTimeout(reconnect, 3000); }
}

async function keepAwake(on) {
  try {
    if (on && state.settings.wake && 'wakeLock' in navigator) state.wakeLock = await navigator.wakeLock.request('screen');
    else if (!on && state.wakeLock) { await state.wakeLock.release(); state.wakeLock = null; }
  } catch { /* not allowed right now */ }
}
document.addEventListener('visibilitychange', () => { if (state.listening && !document.hidden) keepAwake(true); });

$('listen-btn').addEventListener('click', async () => {
  const btn = $('listen-btn');
  if (state.listening) {
    state.listening = false;
    if (state.ws) state.ws.close();
    stopMic(); keepAwake(false);
    btn.setAttribute('aria-pressed', 'false'); $('listen-label').textContent = 'Start listening';
    CATS.forEach((c) => { $(`conf-${c}`).style.width = '0'; });
    setConn('Not listening', 'off');
    return;
  }
  $('listen-label').textContent = 'Starting…';
  try {
    const audio = await startMic();
    state.listening = true;
    await openSocket(audio.ctx.sampleRate);
    vibrate(60); // also unlocks vibration on browsers that need a tap first
    keepAwake(true);
    btn.setAttribute('aria-pressed', 'true'); $('listen-label').textContent = 'Stop listening';
  } catch (err) {
    state.listening = false; stopMic();
    $('listen-label').textContent = 'Start listening';
    setConn(err.name === 'NotAllowedError' ? 'Microphone blocked. Allow it in your browser settings.' : err.message, 'error');
  }
});

// ---------- settings ----------
function bindSettings() {
  const s = state.settings;
  $('sensitivity').value = s.sensitivity;
  $('repeat').value = String(s.repeat_s);
  $('opt-vibrate').checked = s.vibrate; $('opt-flash').checked = s.flash; $('opt-wake').checked = s.wake;
  $('sensitivity').addEventListener('change', (e) => { s.sensitivity = Number(e.target.value); saveSettings(); });
  $('repeat').addEventListener('change', (e) => { s.repeat_s = Number(e.target.value); saveSettings(); });
  $('opt-vibrate').addEventListener('change', (e) => { s.vibrate = e.target.checked; saveSettings(); });
  $('opt-flash').addEventListener('change', (e) => { s.flash = e.target.checked; saveSettings(); });
  $('opt-wake').addEventListener('change', (e) => { s.wake = e.target.checked; saveSettings(); keepAwake(state.listening && s.wake); });
}

$('teach-rec').addEventListener('click', async () => {
  const btn = $('teach-rec'); const status = $('teach-status');
  const label = $('teach-label').value;
  const wasOn = !!state.audio;
  try {
    const audio = await startMic();
    state.recorder = { chunks: [], sampleRate: audio.ctx.sampleRate };
    btn.disabled = true;
    for (let s = 5; s > 0; s--) { status.textContent = `Recording… ${s}`; await new Promise((r) => setTimeout(r, 1000)); }
    const { chunks, sampleRate } = state.recorder; state.recorder = null;
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const all = new Int16Array(n); let o = 0; chunks.forEach((c) => { all.set(c, o); o += c.length; });
    const r = await fetch(`/api/samples?label=${label}&sample_rate=${sampleRate}`, {
      method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: all.buffer });
    const j = await r.json();
    status.textContent = r.ok ? `Saved. You have ${j.count} ${label} recording${j.count === 1 ? '' : 's'}.` : `Not saved: ${j.detail}`;
  } catch (err) {
    status.textContent = `Not saved: ${err.message}`;
  } finally {
    state.recorder = null; btn.disabled = false;
    if (!wasOn && !state.listening) stopMic();
  }
});

// ---------- boot ----------
async function boot() {
  $('no-vibe').hidden = canVibrate;
  bindSettings();
  renderHistory();
  try {
    const [status, patterns] = await Promise.all([
      fetch('/api/status').then((r) => r.json()), fetch('/api/patterns').then((r) => r.json())]);
    state.patterns = patterns;
    renderLanes(); renderLearn();
    setConn('Ready', 'off');
    const modes = {
      trained: `Using your trained model. ${status.model || ''}`,
      'zero-shot': "Using YAMNet's built-in sound labels. Train your own model for better accuracy on your streets.",
      demo: 'Demo mode: nothing is detected. Install TensorFlow and restart without --demo.',
    };
    $('model-info').textContent = modes[status.mode] || status.mode;
  } catch {
    setConn("Can't reach the Haptilisten server", 'error');
  }
}
boot();
