// Garage Lens: on-device object detection (SSD-Lite MobileNet v2, COCO) + price estimates.
{
const $ = id => document.getElementById(id);
const video = $('video'), still = $('still'), fx = $('fx'), ctx = fx.getContext('2d');
const REGIONS = 1917; // candidate boxes the detector scores on every pass

// COCO class id -> [label, typical garage-sale ask $, typical resale value $]
// Only things people sell at garage sales get a tag; people, pets, food and street objects are ignored.
const PRICE = {
  2:['Bicycle',40,130], 4:['Motorbike',900,1700], 9:['Boat',350,800], 15:['Bench',25,60],
  27:['Backpack',5,18], 28:['Umbrella',2,8], 31:['Handbag',6,35], 32:['Tie',1,5], 33:['Suitcase',10,40],
  34:['Frisbee',1,4], 35:['Skis',15,70], 36:['Snowboard',30,120], 37:['Ball',2,6], 38:['Kite',3,10],
  39:['Baseball bat',5,22], 40:['Baseball glove',5,30], 41:['Skateboard',10,45], 42:['Surfboard',60,220],
  43:['Tennis racket',5,28], 44:['Bottle',1,3], 46:['Wine glass',1,4], 47:['Mug',1,5], 48:['Fork',0.5,2],
  49:['Knife',1,6], 50:['Spoon',0.5,2], 51:['Bowl',2,12], 62:['Chair',10,50], 63:['Couch',60,260],
  64:['Potted plant',5,16], 65:['Bed frame',50,160], 67:['Table',40,190], 72:['TV',25,80],
  73:['Laptop',60,240], 74:['Mouse',3,12], 75:['Remote',1,4], 76:['Keyboard',5,28], 77:['Phone',20,95],
  78:['Microwave',15,45], 79:['Oven',80,220], 80:['Toaster',5,20], 81:['Sink',20,65],
  82:['Refrigerator',100,320], 84:['Book',1,4], 85:['Clock',5,38], 86:['Vase',3,28], 87:['Scissors',1,5],
  88:['Teddy bear',2,12], 89:['Hair dryer',4,16]
};
const NICE = [0.25,0.5,1,2,3,4,5,6,8,10,12,15,20,25,30,35,40,45,50,60,75,80,100,120,125,150,175,200,225,250,300,350,400,450,500,600,700,750,800,900,1000,1200,1500,1800,2000,2500];
const nice = v => NICE.reduce((a,b) => Math.abs(b-v) < Math.abs(a-v) ? b : a);
const money = v => v < 1 ? (v*100|0) + '¢' : '$' + (v >= 1000 ? (v/1000).toFixed(v % 1000 ? 1 : 0) + 'k' : Math.round(v));
const clamp = (v,a=0,b=1) => Math.max(a, Math.min(b, v));
const lerp = (a,b,t) => a + (b-a)*t;
const smooth = (a,b,x) => { const t = clamp((x-a)/(b-a)); return t*t*(3-2*t); };
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

// value score: 0 = faint white (worth little), 1 = bright red (valuable AND underpriced)
function score(ask, worth) {
  const v = clamp(Math.log10(Math.max(worth,0.5)) / 2.4);   // $1 -> 0, ~$250 -> 1
  const d = clamp((worth/Math.max(ask,0.25) - 1) / 3);       // asking full value -> 0, asking a quarter -> 1
  return clamp(Math.pow(v, 0.6) * (0.45 + 0.55*d));
}

// ---- state ----
let model = null, stream = null, mode = 'idle', frozen = false, running = false;
let src = null;         // {el, w, h, fit:'cover'|'contain'}
let tracks = [], nextId = 1, scanTimes = [], scanGap = 60, lastRate = 0, sheetTrack = null, sheetAuto = false;
let sample = null, canAI = false;
const sampler = document.createElement('canvas'); sampler.width = sampler.height = 6;
const sctx = sampler.getContext('2d', { willReadFrequently: true });

// ---- start screen illustration ----
const DEMO = [
  {x:20,y:62,s:26,c:0,p:'$2'}, {x:48,y:40,s:30,c:1,p:'$8'}, {x:78,y:66,s:34,c:2,p:'$15',w:'worth $90'},
  {x:30,y:26,s:16,c:0,p:'50¢'}, {x:70,y:22,s:18,c:0,p:'$3'}
];
$('demo').innerHTML = DEMO.map(d => `
  <div class="obj" style="left:${d.x}%;top:${d.y}%;width:${d.s*0.62}%;height:${d.s*0.7}%"></div>
  <div class="ring r${d.c}" style="left:${d.x}%;top:${d.y}%;width:${d.s}%;aspect-ratio:1"></div>
  <div class="tag t${d.c}" style="left:${d.x}%;top:calc(${d.y}% - ${(d.s/2/0.82).toFixed(2)}% - 8px)">${d.p}${d.w ? `<small>${d.w}</small>` : ''}</div>`).join('');

// ---- model ----
const step = (txt, pct) => { $('loadTxt').textContent = txt; if (pct != null) $('loadBar').style.width = Math.min(100, pct).toFixed(0) + '%'; };
const nextTick = () => new Promise(r => setTimeout(r, 0));

async function loadModel() {
  $('goLive').disabled = $('goPhoto').disabled = true;
  let stage = 'Starting';
  try {
    await tf.ready();
    try { await tf.setBackend('webgl'); } catch (e) {}
    if (tf.getBackend() !== 'webgl') await tf.setBackend('cpu');
    stage = 'Downloading';
    const artifacts = await loadArtifacts();
    stage = 'Building';
    step('Building the model…', 100); await nextTick();
    model = await tf.loadGraphModel({ load: async () => artifacts });
    stage = 'Warming up';
    step('Warming up the GPU…'); await nextTick();
    try { await warmUp(); }
    catch (e) {   // some phones refuse the GPU path: fall back to the CPU rather than hang
      console.warn('GPU warm-up failed, using CPU', e);
      await tf.setBackend('cpu'); model = await tf.loadGraphModel({ load: async () => artifacts }); await warmUp();
    }
    step(`Ready · runs on this phone (${tf.getBackend() === 'webgl' ? 'GPU' : 'CPU'})`, 100);
    $('goLive').disabled = $('goPhoto').disabled = false;
  } catch (e) {
    console.error(e);
    step(`${stage} failed: ${String(e && e.message || e).slice(0, 80)}`);
    $('retry').hidden = false;
  }
}
async function warmUp() {
  const z = tf.zeros([1,300,300,3], 'int32');
  const r = await Promise.race([model.executeAsync(z), new Promise((_, no) => setTimeout(() => no(new Error('GPU timed out')), 30000))]);
  tf.dispose([z, r]);
}

// The weights ship as base64 text (float16), so any static host can serve them.
const WEIGHTS_CHARS = 12023104;   // exact size of model/weights.txt
async function loadArtifacts() {
  step('Loading vision model…', 0);
  const m = await (await fetch('model/model.json', { cache: 'no-cache' })).json();
  const res = await fetch('model/weights.txt');
  if (!res.ok) throw new Error('weights HTTP ' + res.status);
  const want = WEIGHTS_CHARS;
  const text = new Uint8Array(want); let got = 0;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    // Stop as soon as every byte is in: some viewers never send the stream's end signal.
    while (got < want) {
      const r = await Promise.race([reader.read(), new Promise((_, no) => setTimeout(() => no(new Error('download stalled')), 30000))]);
      if (r.done) break;
      const v = r.value, n = Math.min(v.length, want - got);
      text.set(n === v.length ? v : v.subarray(0, n), got); got += n;
      step(`Loading vision model · ${(got/1e6).toFixed(1)} of ${(want/1e6).toFixed(1)} MB`, got/want*90);
    }
    reader.cancel().catch(() => {});
  } else {
    const buf = new Uint8Array(await res.arrayBuffer()); got = Math.min(buf.length, want); text.set(buf.subarray(0, got));
  }
  if (got < want) throw new Error(`download cut short (${(got/1e6).toFixed(1)} MB)`);
  const weightData = await b64decode(text);
  return { modelTopology: m.modelTopology, format: m.format, generatedBy: m.generatedBy, convertedBy: m.convertedBy,
           signature: m.signature, userDefinedMetadata: m.userDefinedMetadata,
           weightSpecs: m.weightsManifest.flatMap(g => g.weights), weightData };
}
// base64 bytes -> ArrayBuffer, in slices so the phone never holds a giant string and the screen keeps updating
async function b64decode(src) {
  const T = new Uint8Array(256).fill(255);
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.split('').forEach((c, i) => T[c.charCodeAt(0)] = i);
  let n = src.length; while (n && T[src[n-1]] === 255) n--;            // trailing '=' or newline
  const out = new Uint8Array(Math.floor(n * 3 / 4)); let o = 0, q = 0, acc = 0;
  const SLICE = 1 << 20;
  for (let s = 0; s < n; s += SLICE) {
    const e = Math.min(n, s + SLICE);
    for (let i = s; i < e; i++) {
      const v = T[src[i]]; if (v === 255) continue;
      acc = (acc << 6) | v;
      if (++q === 4) { out[o++] = acc >> 16 & 255; out[o++] = acc >> 8 & 255; out[o++] = acc & 255; q = 0; acc = 0; }
    }
    step(`Preparing model · ${Math.round(e / n * 100)}%`, 90 + e / n * 10);
    await nextTick();
  }
  if (q === 2) out[o++] = acc >> 4 & 255;
  else if (q === 3) { out[o++] = acc >> 10 & 255; out[o++] = acc >> 2 & 255; }
  return out.buffer.slice(0, o);
}

// one detector pass over a region of the source; returns boxes in source pixels
async function pass(pix, W, H, rx, ry, rw, rh, minScore) {
  const input = tf.tidy(() => tf.image.cropAndResize(pix.expandDims(0).toFloat(),
      [[ry/H, rx/W, (ry+rh)/H, (rx+rw)/W]], [0], [300,300]).toInt());
  const out = await model.executeAsync(input);
  input.dispose();
  const sc = out.find(t => t.shape[t.shape.length-1] !== 4) , bx = out.find(t => t.shape[t.shape.length-1] === 4);
  const [mx, am] = tf.tidy(() => { const s = sc.squeeze([0]); return [s.max(1), s.argMax(1)]; });
  const [scores, classes, boxes] = await Promise.all([mx.data(), am.data(), bx.data()]);
  tf.dispose([out, mx, am]);
  const res = [];
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] < minScore) continue;
    const cls = classes[i] + 1;
    if (!PRICE[cls]) continue;
    const y1 = boxes[i*4], x1 = boxes[i*4+1], y2 = boxes[i*4+2], x2 = boxes[i*4+3];
    res.push({ cls, score: scores[i], box: [rx + x1*rw, ry + y1*rh, (x2-x1)*rw, (y2-y1)*rh] });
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
function nms(list, max = 30) {
  list.sort((a,b) => b.score - a.score);
  const keep = [];
  for (const d of list) {
    if (d.box[2] < 6 || d.box[3] < 6) continue;
    if (keep.some(k => { const [u, c] = iou(k.box, d.box), ar = Math.min(k.box[2]*k.box[3], d.box[2]*d.box[3]) / Math.max(k.box[2]*k.box[3], d.box[2]*d.box[3]);
      return u > 0.45 || (c > 0.8 && (k.cls === d.cls || ar > 0.35)); })) continue;
    keep.push(d);
    if (keep.length >= max) break;
  }
  return keep;
}

// tiled = full frame + overlapping 2x2 tiles, so small items on a crowded table get found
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

// ---- pricing per object (stable for the life of a track) ----
function priceFor(cls, el, box, W, H) {
  const [label, ask0, worth0] = PRICE[cls];
  let seed = cls * 2654435761;
  try {
    sctx.drawImage(el, Math.max(0,box[0]), Math.max(0,box[1]), Math.max(2,Math.min(box[2], W-box[0])), Math.max(2,Math.min(box[3], H-box[1])), 0, 0, 6, 6);
    const d = sctx.getImageData(0,0,6,6).data; let r=0,g=0,b=0;
    for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i+1]; b += d[i+2]; }
    seed ^= ((r/36)>>6) | (((g/36)>>6) << 2) | (((b/36)>>6) << 4);
    seed ^= Math.round(Math.log2(box[2]/box[3] + 0.01) * 2) << 8;
  } catch (e) {}
  const rnd = mulberry(seed >>> 0);
  const ask = nice(ask0 * lerp(0.6, 1.45, rnd()));
  let worth = worth0 * lerp(0.45, 1.6, rnd());
  if (rnd() < 0.14) worth *= 2.3;           // the occasional sleeper
  worth = nice(Math.max(worth, ask * 0.4));
  return { label, ask, worth, low: nice(worth*0.7), high: nice(worth*1.3), s: score(ask, worth), ai: null };
}
function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

// ---- tracking ----
function updateTracks(dets, now, el, W, H) {
  const used = new Set();
  for (const d of dets) {
    let best = null, bi = 0.25;
    for (const t of tracks) {
      if (used.has(t) || t.cls !== d.cls) continue;
      const [u] = iou(t.target, d.box); if (u > bi) { bi = u; best = t; }
    }
    if (best) { best.target = d.box; best.seen = now; best.conf = d.score; used.add(best); }
    else {
      const t = { id: nextId++, cls: d.cls, box: d.box.slice(), target: d.box, born: now, seen: now, conf: d.score, a: 0,
                  p: priceFor(d.cls, el, d.box, W, H) };
      tracks.push(t); used.add(t);
    }
  }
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
    const gone = live && now - t.seen > Math.max(450, scanGap*2.5);
    t.a = clamp(t.a + (gone ? -dt/260 : dt/180));
    for (let i = 0; i < 4; i++) t.box[i] += (t.target[i] - t.box[i]) * (live ? k : 1);
    return !(gone && t.a <= 0);
  });
  const vis = tracks.filter(t => t.a > 0.02).sort((a,b) => a.p.s - b.p.s);
  const top = vis.length ? vis[vis.length-1] : null;
  hits = []; const placed = [];
  const items = vis.map(t => {
    const [bx, by, bw, bh] = t.box;
    const cx = ox + (bx + bw/2)*S, cy = oy + (by + bh/2)*S;
    const r = clamp(Math.sqrt(bw*bh)*S*0.62, 22, Math.min(VW, VH)*0.46);
    return { t, cx, cy, r };
  });
  // circles first
  for (const { t, cx, cy, r } of items) {
    const c = colorOf(t.p.s), a = c.a * t.a;
    ctx.save();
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
  // tags, top-scored placed first so they win the best spot
  for (const { t, cx, cy, r } of items.slice().reverse()) {
    const c = colorOf(t.p.s), hot = c.t > 0.6;
    const txt = money(t.p.ai ? t.p.ai.ask : t.p.ask);
    const sub = hot ? 'worth ' + money(t.p.ai ? t.p.ai.worth : t.p.worth) : '';
    ctx.font = `650 ${hot ? 17 : 15}px -apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif`;
    const tw = ctx.measureText(txt).width;
    let sw = 0; if (sub) { ctx.font = '500 13px -apple-system,BlinkMacSystemFont,system-ui,sans-serif'; sw = ctx.measureText(sub).width; }
    const w = Math.max(tw, sw) + (hot ? 26 : 22), h = sub ? 44 : (hot ? 32 : 28);
    let x = clamp(cx - w/2, 8, VW - w - 8), y = cy - r - 10 - h;
    if (y < topSafe) y = clamp(cy - h/2, topSafe, VH - h - 8);
    for (let n = 0; n < 8; n++) { const hit = placed.find(p => x < p[0]+p[2]+4 && x+w+4 > p[0] && y < p[1]+p[3]+4 && y+h+4 > p[1]); if (!hit) break; y = hit[1] - h - 6; }
    placed.push([x, y, w, h]); hits.push({ t, x, y, w, h, cx, cy, r });
    ctx.save(); ctx.globalAlpha = t.a;
    // stem
    ctx.strokeStyle = rgba(c, c.a*0.7); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(clamp(cx, x+h/2, x+w-h/2), y + h); ctx.lineTo(cx, Math.min(cy - r, y + h + 10) ); ctx.stroke();
    pillPath(x, y, w, h);
    if (hot) { ctx.shadowColor = 'rgba(255,45,45,.7)'; ctx.shadowBlur = 18; ctx.fillStyle = rgba(c, 1); ctx.fill(); ctx.shadowBlur = 0; }
    else { ctx.fillStyle = 'rgba(14,14,16,.62)'; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = rgba(c, Math.max(0.3, c.a)); ctx.stroke(); }
    ctx.fillStyle = hot ? '#fff' : `rgba(255,255,255,${lerp(0.78, 1, c.t*2)})`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = `650 ${hot ? 17 : 15}px -apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif`;
    ctx.fillText(txt, x + w/2, y + (sub ? 15 : h/2 + 0.5));
    if (sub) { ctx.font = '500 13px -apple-system,BlinkMacSystemFont,system-ui,sans-serif'; ctx.fillStyle = 'rgba(255,255,255,.88)'; ctx.fillText(sub, x + w/2, y + 31); }
    if (t.p.ai) { ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(x + w - 7, y + 7, 2.5, 0, 7); ctx.fill(); }
    ctx.restore();
  }
  hud(vis, now);
  autoClose(items, now);
  if (sheetTrack) drawZoom();
}

function hud(vis, now) {
  if (now - lastRate < 250) return; lastRate = now;
  const ask = vis.reduce((s,t) => s + (t.p.ai ? t.p.ai.ask : t.p.ask), 0), worth = vis.reduce((s,t) => s + (t.p.ai ? t.p.ai.worth : t.p.worth), 0);
  const steals = vis.filter(t => t.p.s > 0.62).length;
  $('sum').innerHTML = vis.length ? `<b>${vis.length}</b> item${vis.length > 1 ? 's' : ''} · ${money(ask)} asked · <b>${money(worth)}</b> value${steals ? ` · <em>${steals} steal${steals > 1 ? 's' : ''}</em>` : ''}` : 'Looking for items…';
  $('best').disabled = !vis.length;
  if (mode === 'live' && !frozen) {
    scanTimes = scanTimes.filter(x => now - x < 1000);
    const fps = scanTimes.length;
    $('rate').innerHTML = `<b>${fps}</b> scans/s · <b>${(fps*REGIONS/1000).toFixed(1)}k</b> regions/s`;
  }
}

// auto close-look: hold the phone close to one item and the card opens by itself
let bigSince = 0, bigId = 0, smallSince = 0;
function autoClose(items, now) {
  if (mode !== 'live' || frozen) return;
  const big = items.filter(i => i.t.a > 0.9 && i.r*i.r*Math.PI > VW*VH*0.22).sort((a,b) => b.r - a.r)[0];
  if (!sheetTrack) {
    if (big && big.t.id === bigId) { if (now - bigSince > 800) openSheet(big.t, true); }
    else { bigId = big ? big.t.id : 0; bigSince = now; }
  } else if (sheetAuto) {
    const near = items.find(i => i.t === sheetTrack && i.r*i.r*Math.PI > VW*VH*0.12);
    if (near) smallSince = now; else if (now - smallSince > 700) closeSheet();
  }
}

// ---- live loop ----
async function liveLoop() {
  if (running) return; running = true;
  try {
    while (mode === 'live' && !frozen) {
      if (video.readyState >= 2 && video.videoWidth) {
        const W = video.videoWidth, H = video.videoHeight;
        if (!src || src.el !== video || src.w !== W) src = { el: video, w: W, h: H, fit: 'cover' };
        // scan only what is on screen: more detail for the part of the frame you can see
        const s = Math.max(VW/W, VH/H), vw = Math.min(W, VW/s), vh = Math.min(H, VH/s);
        const { dets } = await detect(video, W, H, false, 0.38, [(W-vw)/2, (H-vh)/2, vw, vh]);
        const now = performance.now();
        if (scanTimes.length) scanGap = lerp(scanGap, now - scanTimes[scanTimes.length-1], 0.2);
        scanTimes.push(now);
        if (mode === 'live' && !frozen) updateTracks(dets, now, video, W, H);
      } else await new Promise(r => setTimeout(r, 50));
      await new Promise(r => setTimeout(r, 0));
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
  $('note').textContent = m === 'live' ? 'Move closer to any item for a close look.' : 'Tap any tag for a close look.';
}

// analyze a still (photo or frozen frame) with the tiled, more thorough pass
async function analyzeStill(el, W, H, fit) {
  src = { el, w: W, h: H, fit }; tracks = []; closeSheet();
  still.classList.add('on'); drawStill();
  $('rate').textContent = 'Analyzing…'; $('sum').textContent = 'Looking for items…';
  await new Promise(r => setTimeout(r, 30));
  const t0 = performance.now();
  let view = [0, 0, W, H];
  if (fit === 'cover') { const s = Math.max(VW/W, VH/H), vw = Math.min(W, VW/s), vh = Math.min(H, VH/s); view = [(W-vw)/2, (H-vh)/2, vw, vh]; }
  const { dets, regions } = await detect(el, W, H, true, 0.33, view);
  const ms = performance.now() - t0, now = performance.now();
  for (const d of dets) tracks.push({ id: nextId++, cls: d.cls, box: d.box.slice(), target: d.box, born: now, seen: now, conf: d.score, a: 0, p: priceFor(d.cls, el, d.box, W, H) });
  $('rate').innerHTML = `<b>${(regions*REGIONS).toLocaleString()}</b> regions · ${Math.round(ms)} ms`;
  if (!dets.length) $('sum').textContent = 'No sale items found. Try closer.';
  lastRate = 0;
}

function freeze() {
  if (mode !== 'live') return;
  if (frozen) { $('note').textContent = 'Move closer to any item for a close look.'; frozen = false; document.body.classList.remove('frozen'); still.classList.remove('on'); tracks = []; closeSheet(); src = null; $('shutter').setAttribute('aria-label', 'Freeze frame'); liveLoop(); return; }
  const W = video.videoWidth, H = video.videoHeight; if (!W) return;
  const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').drawImage(video, 0, 0);
  frozen = true; document.body.classList.add('frozen'); $('shutter').setAttribute('aria-label', 'Back to live');
  $('note').textContent = 'Tap any tag for a close look. Tap the red button to go live.';
  const waitIdle = async () => { while (running) await new Promise(r => setTimeout(r, 16)); analyzeStill(c, W, H, 'cover'); };
  waitIdle();
}

async function openPhoto(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = new Image(); img.decoding = 'async';
  try { img.src = url; await img.decode(); } catch (e) { $('msg').textContent = "That photo couldn't be opened."; return; }
  const m = 1600 / Math.max(img.naturalWidth, img.naturalHeight), sc = Math.min(1, m);
  const W = Math.round(img.naturalWidth*sc), H = Math.round(img.naturalHeight*sc);
  const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').drawImage(img, 0, 0, W, H);
  URL.revokeObjectURL(url);
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.classList.remove('on');
  enter('photo');
  $('shutter').setAttribute('aria-label', 'Snap another photo');
  analyzeStill(c, W, H, 'contain');
}

// ---- close-look sheet ----
function verdict(p) {
  const ask = p.ai ? p.ai.ask : p.ask, worth = p.ai ? p.ai.worth : p.worth, r = worth / ask;
  if (worth < 4) return `Not worth much. Grab it for ${money(Math.max(0.25, nice(ask*0.5)))} only if you need it.`;
  if (r >= 2.5) return `Steal. Pay the ${money(ask)} before someone else does.`;
  if (r >= 1.5) return `Good deal. Pay it, or try ${money(nice(ask*0.8))}.`;
  if (r >= 0.9) return `Fair price. Offer ${money(nice(ask*0.7))}.`;
  return `Overpriced. Offer ${money(nice(worth*0.6))} or walk.`;
}
function fillSheet(t) {
  const p = t.p, ai = p.ai;
  $('sLabel').textContent = ai ? ai.item : p.label;
  $('sSrc').textContent = ai ? `Claude appraisal · ${ai.confidence || 'medium'} confidence` : `Category estimate · ${Math.round(t.conf*100)}% sure it's a ${p.label.toLowerCase()}`;
  $('sAsk').textContent = money(ai ? ai.ask : p.ask);
  $('sWorth').textContent = money(ai ? ai.worth : p.worth);
  $('sRange').textContent = ai ? `${money(ai.low)} to ${money(ai.high)} resale` : `${money(p.low)} to ${money(p.high)} resale`;
  $('sWorthBox').classList.toggle('hot', colorOf(p.s).t > 0.6);
  $('sMark').style.left = (p.s*100).toFixed(1) + '%';
  $('sVerdict').textContent = ai && ai.verdict ? ai.verdict : verdict(p);
  const tells = ai && Array.isArray(ai.tells) ? ai.tells.slice(0,3) : [];
  $('sTells').replaceChildren(...tells.map(x => { const li = document.createElement('li'); li.textContent = String(x); return li; }));
  const sb = $('sAI'); sb.hidden = !canAI || mode !== 'photo'; sb.classList.remove('busy');
  sb.textContent = ai ? 'Appraise again' : 'Appraise with Claude';
}
function openSheet(t, auto = false) {
  sheetTrack = t; sheetAuto = auto; smallSince = performance.now();
  fillSheet(t);
  $('sheet').classList.toggle('peek', auto); $('sheet').classList.add('on'); $('sheet').setAttribute('aria-hidden', 'false');
  $('scrim').classList.toggle('on', !auto);
}
function closeSheet() {
  sheetTrack = null; sheetAuto = false; aiCtl?.abort();
  $('sheet').classList.remove('on'); $('sheet').setAttribute('aria-hidden', 'true'); $('scrim').classList.remove('on');
}
function cropRect(t) {
  const [x, y, w, h] = t.box, side = Math.max(w, h) * 1.18, cx = x + w/2, cy = y + h/2;
  return [cx - side/2, cy - side/2, side, side];
}
function drawZoom() {
  const z = $('zoom'), c = z.getContext('2d'), [x, y, s] = cropRect(sheetTrack);
  c.fillStyle = '#111'; c.fillRect(0, 0, z.width, z.height);
  try { c.drawImage(src.el, x, y, s, s, 0, 0, z.width, z.height); } catch (e) {}
}

// Claude appraisal (only where the host offers it: the Claude viewer, photo mode)
let aiCtl = null;
async function appraise() {
  const t = sheetTrack; if (!t || !sample) return;
  const sb = $('sAI'); sb.classList.add('busy'); sb.textContent = 'Taking a closer look…';
  try {
    const [x, y, s] = cropRect(t), c = document.createElement('canvas'); c.width = c.height = 640;
    c.getContext('2d').drawImage(src.el, x, y, s, s, 0, 0, 640, 640);
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.88));
    aiCtl = new AbortController();
    const prompt = `You are an expert garage-sale and resale appraiser in the US. The photo is a close crop of one item at a garage sale. An object detector thinks it is a "${t.p.label}".
Identify the item as specifically as you can (brand, model, era, material) from what is visible. Then estimate:
- ask: what a typical garage-sale seller would ask for it, in USD
- worth: its realistic resale value in USD (eBay sold listings / Facebook Marketplace) in the condition shown
- low, high: a realistic resale range in USD
Reply with JSON only: {"item": string (short name, max 5 words), "ask": number, "worth": number, "low": number, "high": number, "confidence": "low"|"medium"|"high", "verdict": string (one short sentence telling the buyer what to pay or offer), "tells": [up to 3 short strings: what to check before buying]}`;
    const r = await sample.json(prompt, { images: [blob], signal: aiCtl.signal });
    const num = v => Math.max(0.25, Number(v) || 0);
    if (!r || !r.item) throw new Error('empty');
    t.p.ai = { item: String(r.item).slice(0, 60), ask: num(r.ask), worth: num(r.worth), low: num(r.low || r.worth*0.7), high: num(r.high || r.worth*1.3),
               confidence: ['low','medium','high'].includes(r.confidence) ? r.confidence : 'medium', verdict: r.verdict ? String(r.verdict).slice(0, 200) : '', tells: Array.isArray(r.tells) ? r.tells.map(String) : [] };
    t.p.s = score(t.p.ai.ask, t.p.ai.worth);
    if (sheetTrack === t) fillSheet(t);
  } catch (e) {
    if (e?.name === 'AbortError') return;
    if (e?.code === 'not_granted') { canAI = false; sb.hidden = true; return; }
    sb.classList.remove('busy');
    sb.textContent = e?.code === 'rate_limited' ? 'Busy right now. Try again in a minute.' : 'Couldn\u2019t appraise. Try again';
  }
}

// ---- input ----
fx.addEventListener('pointerup', e => {
  const x = e.clientX, y = e.clientY;
  const tag = hits.slice().reverse().find(h => x >= h.x-6 && x <= h.x+h.w+6 && y >= h.y-6 && y <= h.y+h.h+6);
  const ring = tag || hits.filter(h => Math.hypot(x-h.cx, y-h.cy) <= h.r).sort((a,b) => a.r - b.r)[0];
  if (ring) openSheet(ring.t); else if (sheetTrack) closeSheet();
});
$('scrim').addEventListener('click', closeSheet);
$('sClose').addEventListener('click', closeSheet);
$('sAI').addEventListener('click', appraise);
$('goLive').addEventListener('click', startLive);
$('retry').addEventListener('click', () => { $('retry').hidden = true; loadModel(); });
$('goPhoto').addEventListener('click', () => $('file').click());
$('pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', e => { openPhoto(e.target.files[0]); e.target.value = ''; });
$('shutter').addEventListener('click', () => mode === 'live' ? freeze() : $('file').click());
$('best').addEventListener('click', () => { const t = tracks.filter(t => t.a > 0.02).sort((a,b) => b.p.s - a.p.s)[0]; if (t) openSheet(t); });
let sy = 0;
$('sheet').addEventListener('touchstart', e => { sy = e.touches[0].clientY; }, { passive: true });
$('sheet').addEventListener('touchend', e => { if (e.changedTouches[0].clientY - sy > 70 && $('sheet').scrollTop <= 0) closeSheet(); });
document.addEventListener('visibilitychange', () => { if (!document.hidden && mode === 'live' && !frozen && stream) { video.play().catch(() => {}); liveLoop(); } });

// ---- boot ----
const inFrame = (() => { try { return self !== top; } catch (e) { return true; } })();
if (inFrame) { $('goPhoto').classList.add('main'); $('goLive').classList.remove('main'); $('copy').querySelector('.go').prepend($('goPhoto')); }
resize();
requestAnimationFrame(render);
loadModel();
if (!inFrame && 'serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
// Claude appraisals light up only where the host provides them
(function hookClaude(n) {
  if (!window.claude?.use) { if (n < 40) setTimeout(() => hookClaude(n + 1), 250); return; }
  window.claude.use('sample').then(async s => {
    if (!s) return;
    try { const lim = await s.limits(); if (lim && lim.images) { sample = s; canAI = true; if (sheetTrack) fillSheet(sheetTrack); } } catch (e) {}
  }).catch(() => {});
})(0);
}
