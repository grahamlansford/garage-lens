// Garage Lens
// 1. Find: SSD-Lite MobileNet v2 (TF.js, WebGL) proposes where objects are, ignoring its own 80-class guess.
// 2. Recognize: MobileCLIP-S0 (ONNX Runtime Web) embeds each object crop; the nearest of 547 catalog items wins.
// 3. Price: each catalog item carries a typical garage-sale ask and resale value.
// Everything runs on the phone. No generative AI.
{
const $ = id => document.getElementById(id);
const video = $('video'), still = $('still'), fx = $('fx'), ctx = fx.getContext('2d');
const REGIONS = 1917;           // candidate boxes the finder scores on every pass
const SIZES = { weights: 12023104, recognizer: 22866566, runtime: 11905541, catalog: 1120256 };

const NICE = [0.25,0.5,1,2,3,4,5,6,8,10,12,15,20,25,30,35,40,45,50,60,75,80,100,120,125,150,175,200,225,250,300,350,400,450,500,600,700,750,800,900,1000,1200,1500,1800,2000,2500];
const nice = v => NICE.reduce((a,b) => Math.abs(b-v) < Math.abs(a-v) ? b : a);
const money = v => v < 1 ? Math.round(v*100) + '¢' : '$' + (v >= 1000 ? (v/1000).toFixed(v % 1000 ? 1 : 0) + 'k' : Math.round(v));
const clamp = (v,a=0,b=1) => Math.max(a, Math.min(b, v));
const lerp = (a,b,t) => a + (b-a)*t;
const smooth = (a,b,x) => { const t = clamp((x-a)/(b-a)); return t*t*(3-2*t); };
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

// value score: 0 = faint white (worth little), 1 = bright red (valuable AND underpriced)
function score(ask, worth) {
  const v = clamp(Math.log10(Math.max(worth,0.5)) / 2.4);   // $1 -> 0, ~$250 -> 1
  const d = clamp((worth/Math.max(ask,0.25) - 1) / 3);       // asking full value -> 0, asking a quarter -> 1
  return clamp(Math.pow(v, 0.6) * (0.45 + 0.55*d));
}

// ---- state ----
let finder = null, recog = null, CAT = null, EMB = null;
let stream = null, mode = 'idle', frozen = false, running = false;
let src = null;         // {el, w, h, fit:'cover'|'contain'}
let tracks = [], nextId = 1, scanTimes = [], idTimes = [], scanGap = 60, lastRate = 0, sheetTrack = null, sheetAuto = false;

// ---- start screen illustration ----
const DEMO = [
  {x:20,y:62,s:26,c:0,p:'$2'}, {x:48,y:40,s:30,c:1,p:'$8'}, {x:78,y:66,s:34,c:2,p:'$15',w:'worth $90'},
  {x:30,y:26,s:16,c:0,p:'50¢'}, {x:70,y:22,s:18,c:0,p:'$3'}
];
$('demo').innerHTML = DEMO.map(d => `
  <div class="obj" style="left:${d.x}%;top:${d.y}%;width:${d.s*0.62}%;height:${d.s*0.7}%"></div>
  <div class="ring r${d.c}" style="left:${d.x}%;top:${d.y}%;width:${d.s}%;aspect-ratio:1"></div>
  <div class="tag t${d.c}" style="left:${d.x}%;top:calc(${d.y}% - ${(d.s/2/0.82).toFixed(2)}% - 8px)">${d.p}${d.w ? `<small>${d.w}</small>` : ''}</div>`).join('');

// ---- loading ----
const step = (txt, pct) => { $('loadTxt').textContent = txt; if (pct != null) $('loadBar').style.width = Math.min(100, pct).toFixed(0) + '%'; };
const nextTick = () => new Promise(r => setTimeout(r, 0));
const TOTAL = Object.values(SIZES).reduce((a,b) => a + b, 0);
let doneBytes = 0;

// Downloads exactly `size` bytes and stops: some viewers never send the stream's end signal.
async function fetchBytes(url, size, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} HTTP ${res.status}`);
  const out = new Uint8Array(size); let got = 0;
  const show = () => step(`${label} · ${((doneBytes + got)/1e6).toFixed(1)} of ${(TOTAL/1e6).toFixed(0)} MB`, (doneBytes + got)/TOTAL*96);
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    while (got < size) {
      const r = await Promise.race([reader.read(), sleep(30000).then(() => { throw new Error('download stalled'); })]);
      if (r.done) break;
      const v = r.value, n = Math.min(v.length, size - got);
      out.set(n === v.length ? v : v.subarray(0, n), got); got += n; show();
    }
    reader.cancel().catch(() => {});
  } else { const b = new Uint8Array(await res.arrayBuffer()); got = Math.min(b.length, size); out.set(b.subarray(0, got)); }
  if (got < size) throw new Error(`${url} cut short`);
  doneBytes += size;
  return out;
}

async function loadAll() {
  $('goLive').disabled = $('goPhoto').disabled = true;
  let stage = 'Starting';
  doneBytes = 0;
  try {
    // object finder
    await tf.ready();
    try { await tf.setBackend('webgl'); } catch (e) {}
    if (tf.getBackend() !== 'webgl') await tf.setBackend('cpu');
    stage = 'Download';
    const m = await (await fetch('model/model.json')).json();
    const weightText = await fetchBytes('model/weights.txt', SIZES.weights, 'Downloading object finder');
    const recogBytes = await fetchBytes('model/recognizer.onnx', SIZES.recognizer, 'Downloading recognizer');
    const wasm = await fetchBytes('vendor/ort-wasm-simd-threaded.wasm', SIZES.runtime, 'Downloading runtime');
    const catBytes = await fetchBytes('model/catalog.bin', SIZES.catalog, 'Downloading catalog');
    CAT = (await (await fetch('model/catalog.json')).json());
    EMB = new Float32Array(catBytes.buffer);

    stage = 'Finder setup';
    const weightData = await b64decode(weightText);
    step('Starting the object finder…', 97); await nextTick();
    const artifacts = { modelTopology: m.modelTopology, format: m.format, generatedBy: m.generatedBy, convertedBy: m.convertedBy,
      signature: m.signature, userDefinedMetadata: m.userDefinedMetadata, weightSpecs: m.weightsManifest.flatMap(g => g.weights), weightData };
    finder = await tf.loadGraphModel({ load: async () => artifacts });
    try { await warmFinder(); }
    catch (e) { console.warn('GPU warm-up failed, using CPU', e); await tf.setBackend('cpu'); finder = await tf.loadGraphModel({ load: async () => artifacts }); await warmFinder(); }

    stage = 'Recognizer setup';
    step('Starting the recognizer…', 98); await nextTick();
    ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
    ort.env.wasm.wasmBinary = wasm.buffer;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    recog = await ort.InferenceSession.create(recogBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    await embedCanvas(blankCanvas());   // warm up

    step(`Ready · knows ${CAT.items.filter(i => i[1] != null).length} kinds of items · all on this phone`, 100);
    $('goLive').disabled = $('goPhoto').disabled = false;
  } catch (e) {
    console.error(e);
    step(`${stage} failed: ${String(e && e.message || e).slice(0, 80)}`);
    $('retry').hidden = false;
  }
}
async function warmFinder() {
  const z = tf.zeros([1,300,300,3], 'int32');
  const r = await Promise.race([finder.executeAsync(z), sleep(30000).then(() => { throw new Error('GPU timed out'); })]);
  tf.dispose([z, r]);
}
// base64 bytes -> ArrayBuffer, in slices so the phone never holds a giant string
async function b64decode(src) {
  const T = new Uint8Array(256).fill(255);
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.split('').forEach((c, i) => T[c.charCodeAt(0)] = i);
  let n = src.length; while (n && T[src[n-1]] === 255) n--;
  const out = new Uint8Array(Math.floor(n * 3 / 4)); let o = 0, q = 0, acc = 0;
  for (let s = 0; s < n; s += 1 << 20) {
    const e = Math.min(n, s + (1 << 20));
    for (let i = s; i < e; i++) {
      const v = T[src[i]]; if (v === 255) continue;
      acc = (acc << 6) | v;
      if (++q === 4) { out[o++] = acc >> 16 & 255; out[o++] = acc >> 8 & 255; out[o++] = acc & 255; q = 0; acc = 0; }
    }
    step(`Unpacking object finder · ${Math.round(e / n * 100)}%`, 96); await nextTick();
  }
  if (q === 2) out[o++] = acc >> 4 & 255;
  else if (q === 3) { out[o++] = acc >> 10 & 255; out[o++] = acc >> 2 & 255; }
  return out.buffer.slice(0, o);
}

// ---- 1. finder: where are the objects? ----
async function pass(pix, W, H, rx, ry, rw, rh, minScore) {
  const input = tf.tidy(() => tf.image.cropAndResize(pix.expandDims(0).toFloat(),
      [[ry/H, rx/W, (ry+rh)/H, (rx+rw)/W]], [0], [300,300]).toInt());
  const out = await finder.executeAsync(input);
  input.dispose();
  const sc = out.find(t => t.shape[t.shape.length-1] !== 4), bx = out.find(t => t.shape[t.shape.length-1] === 4);
  const [mx, am] = tf.tidy(() => { const s = sc.squeeze([0]); return [s.max(1), s.argMax(1)]; });
  const [scores, classes, boxes] = await Promise.all([mx.data(), am.data(), bx.data()]);
  tf.dispose([out, mx, am]);
  const res = [];
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] < minScore) continue;
    if (classes[i] === 0 && scores[i] > 0.5) continue;    // clearly a person: skip early
    const y1 = boxes[i*4], x1 = boxes[i*4+1], y2 = boxes[i*4+2], x2 = boxes[i*4+3];
    if ((x2-x1)*(y2-y1) > 0.85) continue;                  // the whole scene, not an object
    res.push({ score: scores[i], box: [rx + x1*rw, ry + y1*rh, (x2-x1)*rw, (y2-y1)*rh] });
  }
  return res;
}
function iou(a, b) {
  const x = Math.max(a[0], b[0]), y = Math.max(a[1], b[1]);
  const w = Math.min(a[0]+a[2], b[0]+b[2]) - x, h = Math.min(a[1]+a[3], b[1]+b[3]) - y;
  if (w <= 0 || h <= 0) return [0, 0];
  const i = w*h, m = Math.min(a[2]*a[3], b[2]*b[3]);
  return [i / (a[2]*a[3] + b[2]*b[3] - i), i / m];
}
function nms(list, max = 24) {
  list.sort((a,b) => b.score - a.score);
  const keep = [];
  for (const d of list) {
    if (d.box[2] < 8 || d.box[3] < 8) continue;
    if (keep.some(k => { const [u, c] = iou(k.box, d.box), ar = Math.min(k.box[2]*k.box[3], d.box[2]*d.box[3]) / Math.max(k.box[2]*k.box[3], d.box[2]*d.box[3]);
      return u > 0.45 || (c > 0.8 && ar > 0.35); })) continue;
    keep.push(d);
    if (keep.length >= max) break;
  }
  return keep;
}
async function detect(el, W, H, tiled, minScore, view = [0,0,W,H]) {
  const pix = tf.browser.fromPixels(el);
  try {
    const regions = [view], [vx, vy, vw, vh] = view;
    if (tiled) { const tw = vw*0.6, th = vh*0.6; for (const tx of [vx, vx+vw-tw]) for (const ty of [vy, vy+vh-th]) regions.push([tx, ty, tw, th]); }
    let all = [];
    for (const r of regions) all = all.concat(await pass(pix, W, H, ...r, minScore));
    return { dets: nms(all), regions: regions.length };
  } finally { pix.dispose(); }
}

// ---- 2. recognizer: what is it? ----
let recogQueue = Promise.resolve();
const crop = document.createElement('canvas'); crop.width = crop.height = 256;
const cctx = crop.getContext('2d', { willReadFrequently: true });
function blankCanvas() { cctx.fillStyle = '#808080'; cctx.fillRect(0, 0, 256, 256); return crop; }
function squareAround(box, k) { const [x, y, w, h] = box, s = Math.max(w, h) * k; return [x + w/2 - s/2, y + h/2 - s/2, s, s]; }
function drawCrop(el, r) {
  cctx.fillStyle = '#808080'; cctx.fillRect(0, 0, 256, 256);
  cctx.imageSmoothingQuality = 'high';
  cctx.drawImage(el, r[0], r[1], r[2], r[3], 0, 0, 256, 256);
  return crop;
}
async function embedCanvas(c) {
  const d = cctx.getImageData(0, 0, 256, 256).data, n = 256*256, x = new Float32Array(3*n);
  for (let i = 0; i < n; i++) { x[i] = d[i*4] / 255; x[n+i] = d[i*4+1] / 255; x[2*n+i] = d[i*4+2] / 255; }
  const job = recogQueue.then(() => recog.run({ pixel_values: new ort.Tensor('float32', x, [1, 3, 256, 256]) }));
  recogQueue = job.catch(() => {});     // one recognition at a time
  const out = await job;
  const v = out.image_embeds.data; let s = 0; for (const a of v) s += a*a; s = Math.sqrt(s) || 1;
  idTimes.push(performance.now());
  return Float32Array.from(v, a => a / s);
}
async function embedBox(el, box, ks = [1.12]) {
  const acc = new Float32Array(512);
  for (const k of ks) { const v = await embedCanvas(drawCrop(el, squareAround(box, k))); for (let i = 0; i < 512; i++) acc[i] += v[i]; }
  return acc;
}
// nearest catalog items to an (unnormalized, summed) embedding
function rank(sum, n = 5) {
  let s = 0; for (const a of sum) s += a*a; s = Math.sqrt(s) || 1;
  const N = CAT.items.length, sims = new Float32Array(N);
  for (let j = 0; j < N; j++) { let d = 0; const o = j*512; for (let i = 0; i < 512; i++) d += EMB[o+i] * sum[i]; sims[j] = d / s; }
  let mx = -1e9; for (const v of sims) mx = Math.max(mx, v);
  let z = 0; const p = Array.from(sims, v => { const e = Math.exp(100*(v - mx)); z += e; return e; });
  return [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, n).map(j => ({ j, p: p[j] / z }));
}
function applyRank(t) {
  const r = rank(t.emb);
  t.alts = r; t.pick = t.userPick ?? r[0].j;
  const [name, ask, worth] = CAT.items[t.pick];
  t.p = ask == null ? null : { label: cap(name), ask, worth, low: nice(worth*0.65), high: nice(worth*1.4), s: score(ask, worth) };
  t.conf = t.userPick != null ? 1 : r[0].p;
  if (sheetTrack === t) fillSheet(t);
}
async function identify(t, el, ks) {
  const v = await embedBox(el, t.target, ks);
  if (!t.emb) t.emb = v; else for (let i = 0; i < 512; i++) t.emb[i] += v[i];   // vote across looks
  t.looks = (t.looks || 0) + ks.length; t.idAt = performance.now();
  applyRank(t);
}

// ---- tracking ----
function newTrack(box, now, score, manual = false) {
  return { id: nextId++, box: box.slice(), target: box, born: now, seen: now, conf: 0, det: score, a: 0, p: undefined, emb: null, looks: 0, idAt: 0, manual };
}
function updateTracks(dets, now) {
  const used = new Set();
  for (const d of dets) {
    let best = null, bi = 0.3;
    for (const t of tracks) { if (used.has(t)) continue; const [u] = iou(t.target, d.box); if (u > bi) { bi = u; best = t; } }
    if (best) {
      const [, , ow, oh] = best.target, [, , nw, nh] = d.box;
      if (Math.abs(Math.log((nw*nh) / (ow*oh))) > 0.7) { best.emb = null; best.looks = 0; best.userPick = undefined; }  // changed a lot: look again
      best.target = d.box; best.seen = now; best.det = d.score; used.add(best);
    } else { const t = newTrack(d.box, now, d.score); tracks.push(t); used.add(t); }
  }
}
// pick the track that most needs a (re)look: unseen first, then the stalest
function nextToIdentify(now) {
  let best = null, bestKey = Infinity;
  for (const t of tracks) {
    if (now - t.seen > 300 || t.userPick != null) continue;
    const key = !t.looks ? -1e9 + t.born : (t.looks >= 6 ? Infinity : t.idAt + 1200 * t.looks);
    if (key < bestKey && (key < now)) { bestKey = key; best = t; }
  }
  return best;
}

// ---- geometry: source px -> screen px ----
let VW = 0, VH = 0, DPR = 1;
function resize() {
  DPR = Math.min(devicePixelRatio || 1, 2); VW = innerWidth; VH = innerHeight;
  for (const c of [fx, still]) { c.width = VW*DPR; c.height = VH*DPR; }
  if (mode === 'photo' && src) drawStill();
}
addEventListener('resize', resize);
function xf() {
  if (!src) return { s: 1, ox: 0, oy: 0 };
  const s = (src.fit === 'cover' ? Math.max : Math.min)(VW/src.w, VH/src.h);
  return { s, ox: (VW - src.w*s)/2, oy: (VH - src.h*s)/2 };
}
function viewOf(W, H, fit) {
  if (fit !== 'cover') return [0, 0, W, H];
  const s = Math.max(VW/W, VH/H), vw = Math.min(W, VW/s), vh = Math.min(H, VH/s);
  return [(W-vw)/2, (H-vh)/2, vw, vh];
}
function drawStill() {
  const c = still.getContext('2d'), { s, ox, oy } = xf();
  c.setTransform(DPR,0,0,DPR,0,0); c.fillStyle = '#000'; c.fillRect(0,0,VW,VH);
  if (src.fit === 'contain') { c.globalAlpha = 0.28; const b = Math.max(VW/src.w, VH/src.h); c.drawImage(src.el, (VW-src.w*b)/2, (VH-src.h*b)/2, src.w*b, src.h*b); c.globalAlpha = 1; }
  c.drawImage(src.el, ox, oy, src.w*s, src.h*s);
}

// ---- rendering ----
function colorOf(s) {
  const t = smooth(0.3, 0.85, s);
  return { t, r: 255, g: Math.round(lerp(255, 45, t)), b: Math.round(lerp(255, 45, t)), a: lerp(0.26, 1, Math.pow(s, 0.75)) };
}
const rgba = (c, a = c.a) => `rgba(${c.r},${c.g},${c.b},${a})`;
function pillPath(x, y, w, h) { const r = h/2; ctx.beginPath(); ctx.moveTo(x+r, y); ctx.arcTo(x+w, y, x+w, y+h, r); ctx.arcTo(x+w, y+h, x, y+h, r); ctx.arcTo(x, y+h, x, y, r); ctx.arcTo(x, y, x+w, y, r); ctx.closePath(); }
const FONT = '-apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif';

let lastFrame = performance.now(), hits = [];
function render(now) {
  requestAnimationFrame(render);
  const dt = Math.min(100, now - lastFrame); lastFrame = now;
  const topSafe = $('stats').getBoundingClientRect().bottom + 8;
  ctx.setTransform(DPR,0,0,DPR,0,0); ctx.clearRect(0,0,VW,VH);
  if (mode !== 'live' && mode !== 'photo') return;
  const k = 1 - Math.exp(-dt/70), { s: S, ox, oy } = xf();
  const live = mode === 'live' && !frozen;
  tracks = tracks.filter(t => {
    const gone = live && now - t.seen > (t.manual ? 5000 : Math.max(450, scanGap*2.5));
    t.a = clamp(t.a + (gone ? -dt/260 : dt/180));
    for (let i = 0; i < 4; i++) t.box[i] += (t.target[i] - t.box[i]) * (live ? k : 1);
    return !(gone && t.a <= 0) || t === sheetTrack;
  });
  // not-for-sale things (people, pets, the yard) get nothing; not-yet-recognized get a faint ring
  const vis = tracks.filter(t => t.a > 0.02 && t.p !== null).sort((a,b) => (a.p?.s ?? -1) - (b.p?.s ?? -1));
  const priced = vis.filter(t => t.p);
  const top = priced.length ? priced[priced.length-1] : null;
  hits = []; const placed = [];
  const items = vis.map(t => {
    const [bx, by, bw, bh] = t.box;
    const cx = ox + (bx + bw/2)*S, cy = oy + (by + bh/2)*S;
    const r = clamp(Math.sqrt(bw*bh)*S*0.62, 22, Math.min(VW, VH)*0.46);
    return { t, cx, cy, r };
  });
  for (const { t, cx, cy, r } of items) {
    ctx.save();
    if (!t.p) {   // still looking
      ctx.setLineDash([3, 6]); ctx.lineWidth = 1; ctx.strokeStyle = `rgba(255,255,255,${0.35*t.a})`;
      ctx.lineDashOffset = reduced ? 0 : -now/60;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2); ctx.stroke(); ctx.restore();
      hits.push({ t, x: cx - 1, y: cy - 1, w: 2, h: 2, cx, cy, r });
      continue;
    }
    const c = colorOf(t.p.s), a = c.a * t.a * (t.conf < 0.3 ? 0.7 : 1);
    if (c.t > 0.35) { ctx.shadowColor = rgba(c, 0.9*t.a); ctx.shadowBlur = lerp(4, 22, c.t); }
    ctx.lineWidth = lerp(1.1, 3, c.t); ctx.strokeStyle = rgba(c, a);
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2); ctx.stroke();
    if (t === top && t.p.s > 0.62 && !reduced) {
      const ph = (now % 1600) / 1600;
      ctx.shadowBlur = 0; ctx.lineWidth = 1.5; ctx.strokeStyle = rgba(c, (1-ph)*0.7*t.a);
      ctx.beginPath(); ctx.arc(cx, cy, r + 4 + ph*18, 0, Math.PI*2); ctx.stroke();
    }
    ctx.restore();
  }
  for (const { t, cx, cy, r } of items.slice().reverse()) {
    if (!t.p) continue;
    const c = colorOf(t.p.s), hot = c.t > 0.6;
    const txt = money(t.p.ask), sub = hot ? 'worth ' + money(t.p.worth) : '';
    ctx.font = `650 ${hot ? 17 : 15}px ${FONT}`;
    const tw = ctx.measureText(txt).width;
    let sw = 0; if (sub) { ctx.font = `500 13px ${FONT}`; sw = ctx.measureText(sub).width; }
    const w = Math.max(tw, sw) + (hot ? 26 : 22), h = sub ? 44 : (hot ? 32 : 28);
    let x = clamp(cx - w/2, 8, VW - w - 8), y = cy - r - 10 - h;
    if (y < topSafe) y = clamp(cy - h/2, topSafe, VH - h - 8);
    for (let n = 0; n < 8; n++) { const hit = placed.find(p => x < p[0]+p[2]+4 && x+w+4 > p[0] && y < p[1]+p[3]+4 && y+h+4 > p[1]); if (!hit) break; y = hit[1] - h - 6; }
    placed.push([x, y, w, h]); hits.push({ t, x, y, w, h, cx, cy, r });
    ctx.save(); ctx.globalAlpha = t.a;
    ctx.strokeStyle = rgba(c, c.a*0.7); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(clamp(cx, x+h/2, x+w-h/2), y + h); ctx.lineTo(cx, Math.min(cy - r, y + h + 10)); ctx.stroke();
    pillPath(x, y, w, h);
    if (hot) { ctx.shadowColor = 'rgba(255,45,45,.7)'; ctx.shadowBlur = 18; ctx.fillStyle = rgba(c, 1); ctx.fill(); ctx.shadowBlur = 0; }
    else { ctx.fillStyle = 'rgba(14,14,16,.62)'; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = rgba(c, Math.max(0.3, c.a)); ctx.stroke(); }
    ctx.fillStyle = hot ? '#fff' : `rgba(255,255,255,${lerp(0.78, 1, c.t*2)})`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = `650 ${hot ? 17 : 15}px ${FONT}`;
    ctx.fillText(txt, x + w/2, y + (sub ? 15 : h/2 + 0.5));
    if (sub) { ctx.font = `500 13px ${FONT}`; ctx.fillStyle = 'rgba(255,255,255,.88)'; ctx.fillText(sub, x + w/2, y + 31); }
    ctx.restore();
  }
  hud(priced, now);
  autoClose(items, now);
  if (sheetTrack) drawZoom();
}

function hud(vis, now) {
  if (now - lastRate < 250) return; lastRate = now;
  const ask = vis.reduce((s,t) => s + t.p.ask, 0), worth = vis.reduce((s,t) => s + t.p.worth, 0);
  const steals = vis.filter(t => t.p.s > 0.62).length;
  $('sum').innerHTML = vis.length ? `<b>${vis.length}</b> item${vis.length > 1 ? 's' : ''} · ${money(ask)} asked · <b>${money(worth)}</b> value${steals ? ` · <em>${steals} steal${steals > 1 ? 's' : ''}</em>` : ''}` : 'Looking for items…';
  $('best').disabled = !vis.length;
  if (mode === 'live' && !frozen) {
    scanTimes = scanTimes.filter(x => now - x < 1000); idTimes = idTimes.filter(x => now - x < 1000);
    $('rate').innerHTML = `<b>${scanTimes.length}</b> scans/s · <b>${(scanTimes.length*REGIONS/1000).toFixed(1)}k</b> regions/s · <b>${idTimes.length}</b> IDs/s`;
  }
}

// auto close-look: hold the phone close to one item and the card opens by itself
let bigSince = 0, bigId = 0, smallSince = 0;
function autoClose(items, now) {
  if (mode !== 'live' || frozen) return;
  const big = items.filter(i => i.t.p && i.t.a > 0.9 && i.r*i.r*Math.PI > VW*VH*0.22).sort((a,b) => b.r - a.r)[0];
  if (!sheetTrack) {
    if (big && big.t.id === bigId) { if (now - bigSince > 800) openSheet(big.t, true); }
    else { bigId = big ? big.t.id : 0; bigSince = now; }
  } else if (sheetAuto) {
    const near = items.find(i => i.t === sheetTrack && i.r*i.r*Math.PI > VW*VH*0.12);
    if (near) smallSince = now; else if (now - smallSince > 700) closeSheet();
  }
}

// ---- live loop: find every frame, recognize one object per frame ----
async function liveLoop() {
  if (running) return; running = true;
  try {
    while (mode === 'live' && !frozen) {
      if (video.readyState >= 2 && video.videoWidth) {
        const W = video.videoWidth, H = video.videoHeight;
        if (!src || src.el !== video || src.w !== W) src = { el: video, w: W, h: H, fit: 'cover' };
        const { dets } = await detect(video, W, H, false, 0.3, viewOf(W, H, 'cover'));
        let now = performance.now();
        if (scanTimes.length) scanGap = lerp(scanGap, now - scanTimes[scanTimes.length-1], 0.2);
        scanTimes.push(now);
        if (mode !== 'live' || frozen) break;
        updateTracks(dets, now);
        const t = sheetTrack && sheetTrack.looks < 8 && now - sheetTrack.seen < 300 && sheetTrack.userPick == null ? sheetTrack : nextToIdentify(now);
        if (t) await identify(t, video, t === sheetTrack ? [1.0, 1.35] : [1.12]);
      } else await sleep(50);
      await sleep(0);
    }
  } catch (e) { console.error(e); $('rate').textContent = 'Scanner paused'; }
  running = false;
}

async function startLive() {
  $('msg').textContent = '';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('nocam');
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } } });
    video.srcObject = stream; await video.play();
  } catch (e) {
    $('msg').textContent = inFrame
      ? 'The live camera is blocked inside this viewer. Snap a photo instead, or open Garage Lens in Safari for live scanning.'
      : 'Camera access was blocked. Allow it in Settings › Safari › Camera, or snap a photo instead.';
    return;
  }
  enter('live'); video.classList.add('on'); still.classList.remove('on');
  $('shutter').setAttribute('aria-label', 'Freeze frame');
  liveLoop();
}
function enter(m) {
  mode = m; frozen = false; tracks = []; closeSheet();
  document.body.classList.add('run'); document.body.classList.remove('frozen');
  $('start').classList.add('gone');
  $('note').textContent = m === 'live' ? 'Move closer for a close look. Tap anything to identify it.' : 'Tap a tag for a close look, or tap anything to identify it.';
}

// stills (photo or frozen frame): thorough tiled search, then recognize every object with two crops
async function analyzeStill(el, W, H, fit) {
  src = { el, w: W, h: H, fit }; tracks = []; closeSheet();
  still.classList.add('on'); drawStill();
  $('rate').textContent = 'Finding items…'; $('sum').textContent = 'Looking for items…';
  await sleep(30);
  const t0 = performance.now();
  const { dets, regions } = await detect(el, W, H, true, 0.25, viewOf(W, H, fit));
  const now = performance.now();
  for (const d of dets) { const t = newTrack(d.box, now, d.score); t.a = 1; tracks.push(t); }
  let i = 0;
  for (const t of tracks.slice()) {
    if (src.el !== el) return;   // user moved on
    $('rate').textContent = `Identifying ${++i} of ${dets.length}…`;
    await identify(t, el, [1.0, 1.3]);
  }
  $('rate').innerHTML = `<b>${(regions*REGIONS).toLocaleString()}</b> regions · <b>${dets.length}</b> IDs · ${((performance.now() - t0)/1000).toFixed(1)} s`;
  if (!tracks.some(t => t.p)) $('sum').textContent = 'No sale items found. Try closer, or tap an item.';
  lastRate = 0;
}
function freeze() {
  if (mode !== 'live') return;
  if (frozen) { $('note').textContent = 'Move closer for a close look. Tap anything to identify it.'; frozen = false; document.body.classList.remove('frozen'); still.classList.remove('on'); tracks = []; closeSheet(); src = null; $('shutter').setAttribute('aria-label', 'Freeze frame'); liveLoop(); return; }
  const W = video.videoWidth, H = video.videoHeight; if (!W) return;
  const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').drawImage(video, 0, 0);
  frozen = true; document.body.classList.add('frozen'); $('shutter').setAttribute('aria-label', 'Back to live');
  $('note').textContent = 'Tap a tag for a close look. Tap the red button to go live.';
  (async () => { while (running) await sleep(16); analyzeStill(c, W, H, 'cover'); })();
}
async function openPhoto(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = new Image(); img.decoding = 'async';
  try { img.src = url; await img.decode(); } catch (e) { $('msg').textContent = "That photo couldn't be opened."; return; }
  const sc = Math.min(1, 1600 / Math.max(img.naturalWidth, img.naturalHeight));
  const W = Math.round(img.naturalWidth*sc), H = Math.round(img.naturalHeight*sc);
  const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').drawImage(img, 0, 0, W, H);
  URL.revokeObjectURL(url);
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.classList.remove('on');
  enter('photo');
  $('shutter').setAttribute('aria-label', 'Snap another photo');
  analyzeStill(c, W, H, 'contain');
}

// tap on something the finder missed: identify whatever is under the finger
async function tapIdentify(x, y) {
  if (!src || !recog) return;
  const { s, ox, oy } = xf(), sx = (x - ox) / s, sy = (y - oy) / s;
  if (sx < 0 || sy < 0 || sx > src.w || sy > src.h) return;
  const side = Math.min(src.w, src.h) * 0.32, box = [sx - side/2, sy - side/2, side, side];
  const el = src.el === video ? snapshot() : src.el;
  const t = newTrack(box, performance.now(), 1, true); t.a = 1; tracks.push(t);
  openSheet(t);
  await identify(t, el, [0.75, 1.0, 1.4]);
  if (t.p === null) { $('sLabel').textContent = 'Not something for sale'; $('sSrc').textContent = `Looks like ${CAT.items[t.pick][0]}. Try tapping right on the item.`; }
}
function snapshot() { const c = document.createElement('canvas'); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext('2d').drawImage(video, 0, 0); return c; }

// ---- close-look sheet ----
function verdict(p) {
  const r = p.worth / p.ask;
  if (p.worth < 4) return `Not worth much. Grab it for ${money(Math.max(0.25, nice(p.ask*0.5)))} only if you need it.`;
  if (r >= 2.5) return `Steal. Pay the ${money(p.ask)} before someone else does.`;
  if (r >= 1.5) return `Good deal. Pay it, or try ${money(nice(p.ask*0.8))}.`;
  if (r >= 0.9) return `Fair price. Offer ${money(nice(p.ask*0.7))}.`;
  return `Overpriced. Offer ${money(nice(p.worth*0.6))} or walk.`;
}
function fillSheet(t) {
  const p = t.p;
  if (!t.alts) {
    $('sLabel').textContent = 'Taking a closer look…'; $('sSrc').textContent = 'Recognizing on this phone';
    for (const id of ['sAsk', 'sWorth']) $(id).textContent = '…';
    $('sRange').textContent = ''; $('sVerdict').textContent = ''; $('sAlts').replaceChildren(); $('altHead').hidden = true;
    return;
  }
  if (p) {
    $('sLabel').textContent = p.label;
    $('sSrc').textContent = t.userPick != null ? 'You picked this' : `${Math.round(t.conf*100)}% match · ${t.looks} look${t.looks > 1 ? 's' : ''} · on-device recognition`;
    $('sAsk').textContent = money(p.ask);
    $('sWorth').textContent = money(p.worth);
    $('sRange').textContent = `${money(p.low)} to ${money(p.high)} resale`;
    $('sWorthBox').classList.toggle('hot', colorOf(p.s).t > 0.6);
    $('sMark').style.left = (p.s*100).toFixed(1) + '%';
    $('sVerdict').textContent = (t.conf < 0.3 && t.userPick == null ? 'Not sure about this one. Pick the right item below. ' : '') + verdict(p);
  }
  const alts = t.alts.filter(a => a.j !== t.pick && CAT.items[a.j][1] != null).slice(0, 4);
  $('altHead').hidden = !alts.length;
  $('sAlts').replaceChildren(...alts.map(a => {
    const b = document.createElement('button'), [n, ask, worth] = CAT.items[a.j];
    b.type = 'button'; b.textContent = `${cap(n)} · ${money(ask)}`; b.title = `worth about ${money(worth)}`;
    b.addEventListener('click', () => { t.userPick = a.j; applyRank(t); });
    return b;
  }));
}
function openSheet(t, auto = false) {
  sheetTrack = t; sheetAuto = auto; smallSince = performance.now();
  fillSheet(t);
  $('sheet').classList.toggle('peek', auto); $('sheet').classList.add('on'); $('sheet').setAttribute('aria-hidden', 'false');
  $('scrim').classList.toggle('on', !auto);
  // a still gets a second, wider look as soon as the card opens
  if (mode === 'photo' || frozen) if (t.looks && t.looks < 4 && !t.manual) identify(t, src.el, [0.9, 1.6]).catch(() => {});
}
function closeSheet() {
  sheetTrack = null; sheetAuto = false;
  $('sheet').classList.remove('on'); $('sheet').setAttribute('aria-hidden', 'true'); $('scrim').classList.remove('on');
}
function drawZoom() {
  const z = $('zoom'), c = z.getContext('2d'), [x, y, s] = squareAround(sheetTrack.box, 1.15);
  c.fillStyle = '#111'; c.fillRect(0, 0, z.width, z.height);
  try { c.drawImage(src.el, x, y, s, s, 0, 0, z.width, z.height); } catch (e) {}
}

// ---- input ----
fx.addEventListener('pointerup', e => {
  const x = e.clientX, y = e.clientY;
  const tag = hits.slice().reverse().find(h => x >= h.x-6 && x <= h.x+h.w+6 && y >= h.y-6 && y <= h.y+h.h+6);
  const ring = tag || hits.filter(h => Math.hypot(x-h.cx, y-h.cy) <= h.r).sort((a,b) => a.r - b.r)[0];
  if (ring) openSheet(ring.t);
  else if (sheetTrack) closeSheet();
  else tapIdentify(x, y);
});
$('scrim').addEventListener('click', closeSheet);
$('sClose').addEventListener('click', closeSheet);
$('goLive').addEventListener('click', startLive);
$('retry').addEventListener('click', () => { $('retry').hidden = true; loadAll(); });
$('goPhoto').addEventListener('click', () => $('file').click());
$('pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', e => { openPhoto(e.target.files[0]); e.target.value = ''; });
$('shutter').addEventListener('click', () => mode === 'live' ? freeze() : $('file').click());
$('best').addEventListener('click', () => { const t = tracks.filter(t => t.a > 0.02 && t.p).sort((a,b) => b.p.s - a.p.s)[0]; if (t) openSheet(t); });
let sy = 0;
$('sheet').addEventListener('touchstart', e => { sy = e.touches[0].clientY; }, { passive: true });
$('sheet').addEventListener('touchend', e => { if (e.changedTouches[0].clientY - sy > 70 && $('sheet').scrollTop <= 0) closeSheet(); });
document.addEventListener('visibilitychange', () => { if (!document.hidden && mode === 'live' && !frozen && stream) { video.play().catch(() => {}); liveLoop(); } });

// ---- boot ----
const inFrame = (() => { try { return self !== top; } catch (e) { return true; } })();
if (inFrame) { $('goPhoto').classList.add('main'); $('goLive').classList.remove('main'); $('copy').querySelector('.go').prepend($('goPhoto')); }
resize();
requestAnimationFrame(render);
loadAll();
if (!inFrame && 'serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
}
