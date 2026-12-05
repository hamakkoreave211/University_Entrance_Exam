const CACHE = 'neko-exam-pwa-20261205-3';

const FILES = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icon-192.png',
  './icon-512.png'
];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE)
      .then(c => c.addAll(FILES.map(url =>
        new Request(url, {cache: 'reload'})
      )))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys.filter(k =>
          k.startsWith('neko-exam-pwa-') &&
          k !== CACHE
        ).map(k => caches.delete(k))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  if (
    e.request.method !== 'GET' ||
    new URL(e.request.url).origin !== self.location.origin
  ) return;

  if (e.request.mode === 'navigate') {
    e.respondWith(
      fetch(e.request, {cache: 'no-store'})
        .then(r => {
          if (r.ok) {
            const copy = r.clone();
            e.waitUntil(
              caches.open(CACHE)
                .then(c => c.put('./index.html', copy))
            );
          }
          return r;
        })
        .catch(() => caches.match('./index.html'))
    );
  } else {
    e.respondWith(
      fetch(e.request)
        .catch(() => caches.match(e.request))
    );
  }
});
