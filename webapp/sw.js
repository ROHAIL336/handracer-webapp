const CACHE_NAME = "hand-racer-v1";
const APP_SHELL = [
  "/",
  "/static/styles.css",
  "/static/js/app.js",
  "/static/js/carGame.js",
  "/static/js/handController.js",
  "/static/js/soundEngine.js",
  "/manifest.json",
  "/icon.svg"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
