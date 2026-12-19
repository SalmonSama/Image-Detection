// Automatically use same-origin when opened locally, and the permanent Cloudflare Tunnel URL on Vercel.
window.__API_BASE__ = (
  window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost"
) ? "" : "https://api-people.jeadsada.dev";
