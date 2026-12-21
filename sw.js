// Garage Lens offline cache.
// Big model files: cache first (they never change under the same name).
// App files: network first, so updates show up on the next visit.
// Every response gets cross-origin isolation headers, which lets the recognizer use several CPU cores.
const CACHE = 'garage-lens-v4';
const BIG = ['vendor/tf.min.js', 'vendor/ort.wasm.min.js', 'vendor/ort-wasm-simd-threaded.mjs', 'vendor/ort-wasm-simd-threaded.wasm',
  'model/model.json', 'model/weights.txt', 'model/recognizer.onnx', 'model/catalog.bin', 'model/catalog.json'];
const APP = ['./', 'index.html', 'app.js', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png'];
self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(APP.concat(BIG))).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
function isolate(r) {
  if (!r || r.status === 0 || r.type === 'opaque') return r;
  const h = new Headers(r.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  const big = BIG.some(p => req.url.endsWith(p));
  e.respondWith((big
    ? caches.match(req).then(r => r || fetch(req))
    : fetch(req).then(r => { if (r.ok) { const c = r.clone(); caches.open(CACHE).then(k => k.put(req, c)); } return r; }).catch(() => caches.match(req))
  ).then(isolate));
});
