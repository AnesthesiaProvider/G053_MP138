"""
Interactive HTML Dashboard for Patna Cooperative Bank - ATM Cash Demand (MP138).
Served at GET / for live viva demonstrations.
"""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MP138 — ATM Cash Demand Dashboard (Group G053)</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
      border-bottom: 1px solid var(--border);
      padding: 20px 32px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .title-block h1 {
      margin: 0;
      font-size: 1.4rem;
      letter-spacing: -0.02em;
    }
    .title-block p {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .badges {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }
    .badge {
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      background: #0f172a;
      border: 1px solid var(--border);
      color: var(--text);
    }
    .badge.ok { border-color: var(--ok); color: var(--ok); }
    .badge.err { border-color: var(--err); color: var(--err); }
    main {
      max-width: 1200px;
      margin: 28px auto;
      padding: 0 24px 48px;
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 24px;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px;
    }
    .card h2 {
      margin: 0 0 14px;
      font-size: 1.1rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }
    .presets {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 16px;
    }
    .btn-preset {
      background: #0f172a;
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 0.8rem;
      cursor: pointer;
    }
    .btn-preset:hover {
      color: var(--text);
      border-color: var(--accent);
    }
    .btn-preset.danger:hover {
      border-color: var(--err);
      color: var(--err);
    }
    .grid-form {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }
    label {
      display: flex;
      flex-direction: column;
      font-size: 0.82rem;
      color: var(--muted);
      gap: 6px;
    }
    input, select {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      font-size: 0.92rem;
    }
    input:focus, select:focus {
      outline: none;
      border-color: var(--accent);
    }
    .btn-primary {
      margin-top: 18px;
      width: 100%;
      background: var(--accent);
      color: #0f172a;
      border: none;
      border-radius: 8px;
      padding: 11px 16px;
      font-size: 0.98rem;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-primary:hover { background: var(--accent-hover); }
    .result-box {
      margin-top: 16px;
      padding: 14px 16px;
      border-radius: 10px;
      background: #0f172a;
      border: 1px solid var(--border);
      display: none;
    }
    .result-box.show { display: block; }
    .result-box.success { border-color: var(--ok); }
    .result-box.error { border-color: var(--err); }
    .result-value {
      font-size: 1.8rem;
      font-weight: 800;
      color: var(--ok);
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-bottom: 18px;
    }
    .kpi {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .kpi .k-label { font-size: 0.78rem; color: var(--muted); }
    .kpi .k-val { font-size: 1.25rem; font-weight: 700; margin-top: 2px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }
    th, td {
      text-align: left;
      padding: 8px 6px;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; }
    .tag {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 600;
    }
    .tag.fixed { background: rgba(34, 197, 94, 0.15); color: var(--ok); }
    .tag.clear { background: rgba(148, 163, 184, 0.15); color: var(--muted); }
    .tag.drift { background: rgba(245, 158, 11, 0.15); color: var(--warn); }
    .links {
      margin-top: 16px;
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .links a {
      color: var(--accent);
      text-decoration: none;
      font-size: 0.85rem;
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 8px;
      background: #0f172a;
    }
    .links a:hover { border-color: var(--accent); }
  </style>
</head>
<body>
  <header>
    <div class="title-block">
      <h1>Patna Cooperative Bank — ATM Cash Demand (MP138)</h1>
      <p>Group G053 · Faculty: Avantika Saklani · Batch 74 · SCSE3040 MLOps</p>
    </div>
    <div class="badges">
      <span id="health-badge" class="badge">Checking /health...</span>
      <span class="badge">Model: Ridge (@champion)</span>
      <span class="badge">Image: mp138-api:1.0</span>
    </div>
  </header>

  <main>
    <!-- Left: Interactive Predictor -->
    <section class="card">
      <h2>Live Cash Demand Predictor (POST /predict)</h2>
      <div class="presets">
        <button type="button" class="btn-preset" onclick="applyPreset('residential')">Residential Sample</button>
        <button type="button" class="btn-preset" onclick="applyPreset('market')">Market Sample</button>
        <button type="button" class="btn-preset" onclick="applyPreset('highway')">Highway Sample</button>
        <button type="button" class="btn-preset danger" onclick="applyPreset('bad_shops')">Test Rule 1 (Shops &gt; 250)</button>
        <button type="button" class="btn-preset danger" onclick="applyPreset('bad_dist')">Test Rule 2 (Dist &lt; 0)</button>
      </div>

      <form id="predict-form" onsubmit="submitPrediction(event)">
        <div class="grid-form">
          <label>Nearby Shops (≤ 250)
            <input type="number" id="nearby_shops" value="45" required />
          </label>
          <label>Days to Salary
            <input type="number" id="days_to_salary" value="12" required />
          </label>
          <label>Footfall Index
            <input type="number" step="0.1" id="footfall_index" value="68.5" required />
          </label>
          <label>Distance to Market km (≥ 0)
            <input type="number" step="0.1" id="distance_to_market_km" value="2.4" required />
          </label>
          <label>Avg Ticket (Rs)
            <input type="number" step="1" id="avg_ticket_rs" value="2800" required />
          </label>
          <label>Other ATMs (1 km)
            <input type="number" id="other_atms_1km" value="5" required />
          </label>
          <label>ATM Type
            <select id="atm_type">
              <option value="standalone">standalone</option>
              <option value="bank_branch">bank_branch</option>
              <option value="mall">mall</option>
            </select>
          </label>
          <label>Area
            <select id="area">
              <option value="Residential">Residential</option>
              <option value="Market">Market</option>
              <option value="Highway">Highway</option>
            </select>
          </label>
        </div>
        <button type="submit" class="btn-primary">Predict Next-Day Withdrawal</button>
      </form>

      <div id="result-box" class="result-box"></div>

      <div class="links">
        <a href="/docs" target="_blank">Swagger API Docs (/docs)</a>
        <a href="/health" target="_blank">Health JSON (/health)</a>
      </div>
    </section>

    <!-- Right: MLOps Pipeline Summary -->
    <section class="card">
      <h2>MLOps Pipeline &amp; Monitoring Summary</h2>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="k-label">v1 Check MAE → v2 Check MAE</div>
          <div class="k-val" style="color: var(--ok);">132.87 → 95.51</div>
        </div>
        <div class="kpi">
          <div class="k-label">Promotion Decision (≥ 10% drop)</div>
          <div class="k-val" style="color: var(--ok);">PROMOTED (28.1% ↓)</div>
        </div>
        <div class="kpi">
          <div class="k-label">Most Drifted Feature (PSI)</div>
          <div class="k-val" style="color: var(--warn);">nearby_shops (3.78)</div>
        </div>
        <div class="kpi">
          <div class="k-label">Worst-Served Group (v1)</div>
          <div class="k-val" style="color: var(--warn);">Highway (291.28)</div>
        </div>
      </div>

      <table>
        <thead>
          <tr><th>Data Issue (7 Checks)</th><th>Finding</th><th>Status</th></tr>
        </thead>
        <tbody>
          <tr><td>Unit Mixup</td><td><code>avg_ticket_rs</code> (Highway × 0.001)</td><td><span class="tag fixed">Fixed</span></td></tr>
          <tr><td>Sentinel Value</td><td><code>other_atms_1km = -999</code> (51 rows)</td><td><span class="tag fixed">Fixed</span></td></tr>
          <tr><td>Duplicate Rows</td><td>49 extra copies removed</td><td><span class="tag fixed">Fixed</span></td></tr>
          <tr><td>Target Typos</td><td>15 rows typed 10× too large</td><td><span class="tag fixed">Fixed</span></td></tr>
          <tr><td>Leaking / Stuck / Spelling</td><td>Not present in <code>train.csv</code></td><td><span class="tag clear">Verified Clean</span></td></tr>
        </tbody>
      </table>
    </section>
  </main>

  <script>
    const PRESETS = {
      residential: { nearby_shops: 45, days_to_salary: 12, footfall_index: 68.5, distance_to_market_km: 2.4, avg_ticket_rs: 2800, other_atms_1km: 5, atm_type: "standalone", area: "Residential" },
      market:      { nearby_shops: 110, days_to_salary: 3, footfall_index: 88.0, distance_to_market_km: 0.6, avg_ticket_rs: 3200, other_atms_1km: 9, atm_type: "bank_branch", area: "Market" },
      highway:     { nearby_shops: 18, days_to_salary: 20, footfall_index: 42.0, distance_to_market_km: 6.5, avg_ticket_rs: 2650, other_atms_1km: 2, atm_type: "standalone", area: "Highway" },
      bad_shops:   { nearby_shops: 251, days_to_salary: 10, footfall_index: 50.0, distance_to_market_km: 2.0, avg_ticket_rs: 2500, other_atms_1km: 3, atm_type: "mall", area: "Market" },
      bad_dist:    { nearby_shops: 50, days_to_salary: 10, footfall_index: 50.0, distance_to_market_km: -1.5, avg_ticket_rs: 2500, other_atms_1km: 3, atm_type: "mall", area: "Highway" },
    };

    function applyPreset(name) {
      const p = PRESETS[name];
      for (const [k, v] of Object.entries(p)) {
        document.getElementById(k).value = v;
      }
      document.getElementById("result-box").className = "result-box";
    }

    async function checkHealth() {
      const badge = document.getElementById("health-badge");
      try {
        const res = await fetch("/health");
        const data = await res.json();
        if (data.status === "ok" && data.model_loaded) {
          badge.textContent = "GET /health: OK (Model Loaded)";
          badge.className = "badge ok";
        } else {
          badge.textContent = "GET /health: Model Not Loaded";
          badge.className = "badge err";
        }
      } catch (e) {
        badge.textContent = "GET /health: Offline";
        badge.className = "badge err";
      }
    }

    async function submitPrediction(e) {
      e.preventDefault();
      const box = document.getElementById("result-box");
      const payload = {
        nearby_shops: parseInt(document.getElementById("nearby_shops").value, 10),
        days_to_salary: parseInt(document.getElementById("days_to_salary").value, 10),
        footfall_index: parseFloat(document.getElementById("footfall_index").value),
        distance_to_market_km: parseFloat(document.getElementById("distance_to_market_km").value),
        avg_ticket_rs: parseFloat(document.getElementById("avg_ticket_rs").value),
        other_atms_1km: parseInt(document.getElementById("other_atms_1km").value, 10),
        atm_type: document.getElementById("atm_type").value,
        area: document.getElementById("area").value,
      };
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (res.ok) {
        box.className = "result-box show success";
        box.innerHTML = `<div style="font-size:0.85rem;color:var(--muted);">Predicted Next-Day Cash Withdrawal</div>
          <div class="result-value">&#8377; ${data.prediction}k <span style="font-size:0.9rem;font-weight:500;color:var(--muted);">(${data.prediction} thousand Rs)</span></div>`;
      } else {
        box.className = "result-box show error";
        const msg = Array.isArray(data.detail) ? data.detail.map(d => `${d.loc.join(".")}: ${d.msg}`).join("<br>") : JSON.stringify(data.detail);
        box.innerHTML = `<div style="font-weight:700;color:var(--err);">HTTP ${res.status} Validation Rejected</div>
          <div style="font-size:0.85rem;margin-top:6px;">${msg}</div>`;
      }
    }

    checkHealth();
  </script>
</body>
</html>
"""
