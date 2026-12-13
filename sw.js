const CACHE='neko-exam-pwa-20261213-redirect1';
const BASE=new URL('./',self.location.href);
const APP=new URL('index（大学受験マスター）.html',BASE).href;
const ROOT=BASE.href;
const ENTRY=new URL('index.html',BASE).href;
const FILES=[ROOT,ENTRY,APP,...['manifest.webmanifest','icon-192.png','icon-512.png'].map(x=>new URL(x,BASE).href)];
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(FILES.map(x=>new Request(x,{cache:'reload'})))).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('neko-exam-pwa-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==BASE.origin||!u.pathname.startsWith(BASE.pathname))return;
 const key=new URL(u.pathname,u.origin).href;
 if(e.request.mode==='navigate'){
  e.respondWith((async()=>{const c=await caches.open(CACHE);try{const r=await fetch(e.request,{cache:'no-store'});if(r.ok&&[ROOT,ENTRY,APP].includes(key))await c.put(key,r.clone());return r;}catch(err){return await c.match(key)||Response.error();}})());
 }else e.respondWith(fetch(e.request).catch(async()=>await caches.match(e.request)||Response.error()));
});
