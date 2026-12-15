const CACHE='neko-exam-pwa-20261215-P85';
const BASE=new URL('./',self.location.href);
const ROOT=BASE.href, ENTRY=new URL('index.html',BASE).href;
const APP=new URL('index（大学受験マスター）.html',BASE).href;
const aliases=[ROOT,ENTRY,APP];
const assets=['manifest.webmanifest','icon-192.png','icon-512.png'].map(x=>new URL(x,BASE).href);
let refreshing;
async function refresh(c){
 if(!refreshing) refreshing=(async()=>{const r=await fetch(ENTRY,{cache:'no-store',signal:AbortSignal.timeout(20000)});if(!r.ok)throw Error('HTTP '+r.status);const html=await r.clone().text();if(!html.includes('exam-ledger-data'))throw Error('Invalid master');await c.put(ENTRY,r.clone());return r;})().finally(()=>{refreshing=null});
 return (await refreshing).clone();
}
self.addEventListener('install',e=>e.waitUntil((async()=>{const c=await caches.open(CACHE);await refresh(c);await self.skipWaiting();})()));
self.addEventListener('activate',e=>e.waitUntil((async()=>{await self.clients.claim();for(const k of await caches.keys())if(k.startsWith('neko-exam-pwa-')&&k!==CACHE)await caches.delete(k);})()));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==BASE.origin)return;
 const key=new URL(u.pathname,u.origin).href;
 if(e.request.mode==='navigate'&&aliases.includes(key)){
  const cache=caches.open(CACHE);const update=cache.then(refresh);
  e.waitUntil(update.catch(()=>{}));
  e.respondWith((async()=>{const c=await cache;if(!u.searchParams.has('v')){const hit=await c.match(ENTRY);if(hit)return hit;}try{return await update;}catch(err){return await c.match(ENTRY)||Response.error();}})());
 }else if(assets.includes(key))e.respondWith((async()=>{const c=await caches.open(CACHE);const hit=await c.match(key);if(hit)return hit;const r=await fetch(e.request);if(r.ok)await c.put(key,r.clone());return r;})());
});
