"""Live FastAPI dashboard for MoD-RoYALe (Win-Rate Curve + 18x32 Placement Heatmap)."""

import json
import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="MoD-RoYALe Dashboard")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    res = await call_next(request)
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["X-Frame-Options"] = "DENY"
    return res


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics")
def get_metrics():
    path = "logs/metrics.json"
    if not os.path.exists(path):
        return JSONResponse({"history": [], "heatmap": []})
    with open(path) as f:
        return JSONResponse(json.load(f))


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MoD-RoYALe — Live AI Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    h1 { margin: 0 0 6px; font-size: 24px; color: #38bdf8; }
    .sub { color: #94a3b8; margin-bottom: 20px; font-size: 14px; }
    .grid { display: grid; grid-template-columns: 1.4fr 1fr; gap: 20px; }
    .card { background: #1e293b; border-radius: 12px; padding: 18px; border: 1px solid #334155; }
    .stats { display: flex; gap: 16px; margin-bottom: 16px; }
    .stat { background: #0f172a; padding: 12px 16px; border-radius: 8px; flex: 1; }
    .stat b { font-size: 20px; color: #22c55e; display: block; }
    .heatmap { display: grid; grid-template-columns: repeat(18, 1fr); gap: 2px; max-width: 360px; margin: auto; }
    .cell { aspect-ratio: 1; border-radius: 2px; }
    .skip-link { position: absolute; left: -9999px; top: 8px; background: #38bdf8; color: #0f172a; padding: 8px 12px; border-radius: 6px; font-weight: 600; }
    .skip-link:focus { left: 12px; z-index: 100; }
    .sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; }
    *:focus-visible { outline: 2px solid #38bdf8; outline-offset: 2px; }
    @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
  </style>
</head>
<body>
  <a href="#main" class="skip-link">Skip to main content</a>
  <main id="main">
  <h1>MoD-RoYALe — Live Training &amp; Placement Dashboard</h1>
  <div class="sub">1,143,530 Params (&lt;10M) | Blank Random Weights | Recurrent PPO</div>
  <div class="stats" aria-live="polite">
    <div class="stat"><span>Latest Epoch</span><b id="ep">-</b></div>
    <div class="stat"><span>Latest Win Rate</span><b id="wr">-</b></div>
    <div class="stat"><span>Best Win Rate</span><b id="best">-</b></div>
    <div class="stat"><span>Avg Damage</span><b id="dmg">-</b></div>
  </div>
  <div class="grid">
    <div class="card">
      <h2>Win-Rate Progression (Epoch 1 → Final)</h2>
      <canvas id="chart" role="img" aria-label="Win-rate progression chart across epochs" aria-describedby="chart-summary"></canvas>
      <p id="chart-summary" class="sr-only" aria-live="polite"></p>
      <noscript><p>Enable JavaScript to view the live chart, or query /api/metrics directly.</p></noscript>
    </div>
    <div class="card">
      <h2>18×32 Arena Placement Heatmap</h2>
      <div class="heatmap" id="hm" role="img" aria-label="18 by 32 arena placement heatmap"></div>
    </div>
  </div>
  </main>
  <script>
    const ctx = document.getElementById('chart').getContext('2d');
    const chart = new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets: [{ label: 'Win Rate (%)', data: [], borderColor: '#38bdf8', tension: 0.3, fill: true, backgroundColor: 'rgba(56,189,248,0.12)' }] },
      options: { scales: { y: { min: 0, max: 100 } } }
    });
    async function refresh() {
      const res = await fetch('/api/metrics');
      const d = await res.json();
      const h = d.history || [];
      if (h.length) {
        const last = h[h.length - 1];
        const best = Math.max(...h.map(x => x.win_rate));
        document.getElementById('ep').textContent = last.epoch;
        document.getElementById('wr').textContent = (last.win_rate * 100).toFixed(1) + '%';
        document.getElementById('best').textContent = (best * 100).toFixed(1) + '%';
        document.getElementById('dmg').textContent = Math.round(last.avg_damage);
        chart.data.labels = h.map(x => 'E' + x.epoch);
        chart.data.datasets[0].data = h.map(x => (x.win_rate * 100).toFixed(1));
        chart.update();
      }
      const hm = d.heatmap || [];
      const el = document.getElementById('hm');
      if (hm.length) {
        let maxV = 1;
        hm.forEach(r => r.forEach(v => { if (v > maxV) maxV = v; }));
        if (!el.children.length) {
          for (let i = 0; i < hm.length * hm[0].length; i++) {
            const c = document.createElement('div');
            c.className = 'cell';
            el.appendChild(c);
          }
        }
        let idx = 0;
        for (let y = hm.length - 1; y >= 0; y--) {
          for (let x = 0; x < hm[y].length; x++) {
            const a = Math.min(1, hm[y][x] / maxV);
            const isRiver = (y === 15 || y === 16) && a === 0;
            el.children[idx++].style.background = isRiver ? '#0ea5e9' : `rgba(249, 115, 22, ${0.08 + 0.92 * a})`;
          }
        }
      }
    }
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>"""
