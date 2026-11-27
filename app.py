import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

USD_TO_INR = 83.50  # Adjust exchange rate as needed

MODEL_PATH = os.environ.get("MODEL_PATH", "pipe.pkl")
DF_PATH = os.environ.get("DF_PATH", "df.pkl")


def load_artifacts():
    model = None
    df = None
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
        except Exception as exc:
            print(f"[WARN] Could not load {MODEL_PATH}: {exc}")

    if os.path.exists(DF_PATH):
        try:
            with open(DF_PATH, "rb") as f:
                df = pickle.load(f)
        except Exception as exc:
            print(f"[WARN] Could not load {DF_PATH}: {exc}")

    return model, df


MODEL, DF = load_artifacts()


def rule_based_valuation_inr(specs: dict) -> float:
    """Fallback valuation estimator in INR when pipe.pkl is unavailable."""
    brand_base = {
        "Apple": 78000,
        "Asus": 54000,
        "Lenovo": 50000,
        "HP": 49000,
        "Dell": 51000,
        "MSI": 58000,
        "Acer": 45000,
    }
    type_mult = {
        "Ultrabook": 1.12,
        "Gaming": 1.22,
        "Workstation": 1.30,
        "2 in 1 Convertible": 1.08,
        "Notebook": 1.00,
        "Netbook": 0.85,
    }
    cpu_add = {
        "Intel Core i3": 0,
        "Intel Core i5": 9500,
        "Intel Core i7": 21000,
        "Intel Core i9": 34000,
        "AMD Ryzen 5": 8500,
        "AMD Ryzen 7": 19500,
        "Apple M1/M2/M3": 24000,
        "Other Intel Processor": 4000,
    }
    gpu_add = {
        "Intel": 2500,
        "AMD": 5500,
        "Nvidia": 14500,
    }
    os_add = {
        "Windows": 3000,
        "Mac": 5000,
        "Linux / Other": 0,
    }

    company = specs.get("company", "Lenovo")
    ltype = specs.get("type_name", "Notebook")
    ram = float(specs.get("ram", 8))
    weight = float(specs.get("weight", 1.8))
    touchscreen = 1 if str(specs.get("touchscreen", "No")).lower() in ("1", "yes", "true") else 0
    ips = 1 if str(specs.get("ips", "No")).lower() in ("1", "yes", "true") else 0
    ppi = float(specs.get("ppi", 141))
    cpu = specs.get("cpu", "Intel Core i5")
    hdd = float(specs.get("hdd", 0))
    ssd = float(specs.get("ssd", 256))
    gpu = specs.get("gpu", "Intel")
    os_name = specs.get("os", "Windows")

    base = brand_base.get(company, 48000) * type_mult.get(ltype, 1.0)
    price = (
        base
        + (ram * 1350.0)
        + (ssd * 28.0)
        + (hdd * 4.5)
        + max(0.0, (ppi - 120.0) * 65.0)
        + (touchscreen * 4200.0)
        + (ips * 3200.0)
        + cpu_add.get(cpu, 6000)
        + gpu_add.get(gpu, 3000)
        + os_add.get(os_name, 0)
        - max(0.0, (weight - 1.6) * 2200.0)
    )
    return max(15000.0, round(price, 2))


def ml_valuation_inr(specs: dict) -> float | None:
    """Runs trained scikit-learn pipeline if pipe.pkl is loaded."""
    if MODEL is None:
        return None

    touchscreen = 1 if str(specs.get("touchscreen", "No")).lower() in ("1", "yes", "true") else 0
    ips = 1 if str(specs.get("ips", "No")).lower() in ("1", "yes", "true") else 0

    row = pd.DataFrame([{
        "Company": specs.get("company", "Lenovo"),
        "TypeName": specs.get("type_name", "Notebook"),
        "Ram": int(float(specs.get("ram", 8))),
        "Weight": float(specs.get("weight", 1.8)),
        "Touchscreen": touchscreen,
        "Ips": ips,
        "ppi": float(specs.get("ppi", 141)),
        "Cpu brand": specs.get("cpu", "Intel Core i5"),
        "HDD": int(float(specs.get("hdd", 0))),
        "SSD": int(float(specs.get("ssd", 256))),
        "Gpu brand": specs.get("gpu", "Intel"),
        "os": specs.get("os", "Windows"),
    }])

    pred = MODEL.predict(row)[0]
    # Many laptop price datasets use log(price); exp if value looks like log-price
    if pred < 20:
        pred = np.exp(pred)
    return max(10000.0, round(float(pred), 2))


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Valuation AI Engine — Interactive Laptop Estimator</title>
  <style>
    :root {
      --bg: #070b17;
      --panel: #0e1529;
      --panel-2: #131c36;
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #ec4899;
      --accent-2: #8b5cf6;
      --ok: #10b981;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body {
      background: radial-gradient(circle at top left, rgba(139, 92, 246, 0.14), transparent 40%),
                  radial-gradient(circle at top right, rgba(236, 72, 153, 0.12), transparent 40%),
                  var(--bg);
      color: var(--text);
      min-height: 100vh;
      padding: 24px;
    }
    .container { max-width: 1220px; margin: 0 auto; }
    .topbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; background: var(--panel); border: 1px solid var(--border);
      padding: 16px 22px; border-radius: 16px; margin-bottom: 22px;
    }
    .brand { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 1.15rem; }
    .logo {
      width: 34px; height: 34px; border-radius: 10px;
      background: linear-gradient(135deg, var(--accent-2), var(--accent));
      display: grid; place-items: center; font-size: 1rem;
    }
    .status-pill {
      padding: 7px 14px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
      border: 1px solid var(--border);
      background: rgba(245, 158, 11, 0.12); color: #fcd34d;
    }
    .status-pill.ml-active {
      background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.35);
    }
    .presets {
      display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px;
    }
    .preset-btn {
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 10px; cursor: pointer; font-size: 0.85rem;
      transition: 0.18s ease;
    }
    .preset-btn:hover { border-color: var(--accent); transform: translateY(-1px); }
    .grid {
      display: grid; grid-template-columns: 1.55fr 1fr; gap: 22px;
    }
    @media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 18px; padding: 22px;
    }
    .card-title {
      font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--muted); margin-bottom: 18px; font-weight: 700;
    }
    .form-grid {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px;
    }
    @media (max-width: 680px) { .form-grid { grid-template-columns: 1fr; } }
    .field label {
      display: block; font-size: 0.8rem; color: var(--muted); margin-bottom: 6px;
    }
    .field select, .field input {
      width: 100%; background: var(--panel-2); color: var(--text);
      border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
      font-size: 0.92rem; outline: none;
    }
    .field select:focus, .field input:focus { border-color: var(--accent-2); }
    .actions {
      display: flex; gap: 12px; margin-top: 20px;
    }
    .run-btn {
      flex: 1; padding: 13px 18px; border: none; border-radius: 12px;
      background: linear-gradient(90deg, var(--accent-2), var(--accent));
      color: white; font-weight: 700; font-size: 0.96rem; cursor: pointer;
      transition: opacity 0.2s ease, transform 0.15s ease;
    }
    .run-btn:hover { opacity: 0.95; transform: translateY(-1px); }
    .reset-btn {
      padding: 13px 16px; border-radius: 12px; background: var(--panel-2);
      color: var(--muted); border: 1px solid var(--border); cursor: pointer; font-weight: 600;
    }
    .metric-box {
      background: var(--panel-2); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px; margin-bottom: 14px;
    }
    .metric-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
    .metric-inr { font-size: 2rem; font-weight: 800; color: #a5b4fc; margin-top: 6px; }
    .metric-usd { font-size: 1.35rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
    .metric-mode { font-size: 1.05rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
    .spec-summary {
      font-size: 0.84rem; color: var(--muted); line-height: 1.5;
      background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border);
      border-radius: 12px; padding: 12px 14px; margin-bottom: 12px;
    }
    .note-box {
      background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.3);
      color: #fde68a; border-radius: 12px; padding: 12px 14px; font-size: 0.8rem; line-height: 1.45;
    }
    code { background: rgba(0,0,0,0.35); padding: 2px 6px; border-radius: 6px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div class="brand">
        <div class="logo">⚡</div>
        <span>Valuation AI Engine</span>
      </div>
      <div id="statusBadge" class="status-pill {{ 'ml-active' if ml_loaded else '' }}">
        {{ '● Online (ML Model Active)' if ml_loaded else '● Offline (Fallback Active)' }}
      </div>
    </div>

    <div class="presets">
      <button type="button" class="preset-btn" onclick="applyPreset('budget')">Budget Student</button>
      <button type="button" class="preset-btn" onclick="applyPreset('gaming')">Gaming Rig</button>
      <button type="button" class="preset-btn" onclick="applyPreset('ultrabook')">Creator Ultrabook</button>
      <button type="button" class="preset-btn" onclick="applyPreset('mac')">Apple MacBook</button>
    </div>

    <div class="grid">
      <form id="valuationForm" class="card">
        <div class="card-title">⚙ Hardware Specifications</div>
        <div class="form-grid">
          <div class="field">
            <label for="company">Brand / Company</label>
            <select id="company" name="company">
              {% for b in ["Lenovo", "HP", "Dell", "Asus", "Acer", "MSI", "Apple"] %}
              <option value="{{ b }}" {{ 'selected' if b == 'Lenovo' else '' }}>{{ b }}</option>
              {% endfor %}
            </select>
          </div>
          <div class="field">
            <label for="type_name">Type / Category</label>
            <select id="type_name" name="type_name">
              {% for t in ["Gaming", "Notebook", "Ultrabook", "2 in 1 Convertible", "Workstation", "Netbook"] %}
              <option value="{{ t }}" {{ 'selected' if t == 'Gaming' else '' }}>{{ t }}</option>
              {% endfor %}
            </select>
          </div>
          <div class="field">
            <label for="ram">RAM Memory (GB)</label>
            <select id="ram" name="ram">
              {% for r in [4, 8, 12, 16, 24, 32, 64] %}
              <option value="{{ r }}" {{ 'selected' if r == 12 else '' }}>{{ r }} GB</option>
              {% endfor %}
            </select>
          </div>

          <div class="field">
            <label for="weight">Weight (kg)</label>
            <input id="weight" name="weight" type="number" step="0.05" min="0.6" max="5.0" value="1.8" />
          </div>
          <div class="field">
            <label for="touchscreen">Touchscreen</label>
            <select id="touchscreen" name="touchscreen">
              <option value="No" selected>No</option>
              <option value="Yes">Yes</option>
            </select>
          </div>
          <div class="field">
            <label for="ips">IPS Panel</label>
            <select id="ips" name="ips">
              <option value="No" selected>No</option>
              <option value="Yes">Yes</option>
            </select>
          </div>

          <div class="field">
            <label for="ppi">Display PPI</label>
            <input id="ppi" name="ppi" type="number" step="1" min="80" max="400" value="141" />
          </div>
          <div class="field">
            <label for="cpu">Processor Tier</label>
            <select id="cpu" name="cpu">
              {% for c in ["Intel Core i3", "Intel Core i5", "Intel Core i7", "Intel Core i9", "AMD Ryzen 5", "AMD Ryzen 7", "Apple M1/M2/M3", "Other Intel Processor"] %}
              <option value="{{ c }}" {{ 'selected' if c == 'Intel Core i5' else '' }}>{{ c }}</option>
              {% endfor %}
            </select>
          </div>
          <div class="field">
            <label for="hdd">HDD Storage (GB)</label>
            <select id="hdd" name="hdd">
              {% for h in [0, 500, 1000, 2000] %}
              <option value="{{ h }}" {{ 'selected' if h == 0 else '' }}>{{ h }} GB</option>
              {% endfor %}
            </select>
          </div>

          <div class="field">
            <label for="ssd">SSD Storage (GB)</label>
            <select id="ssd" name="ssd">
              {% for s in [0, 128, 256, 512, 1024, 2048] %}
              <option value="{{ s }}" {{ 'selected' if s == 256 else '' }}>{{ s }} GB</option>
              {% endfor %}
            </select>
          </div>
          <div class="field">
            <label for="gpu">Graphics Vendor</label>
            <select id="gpu" name="gpu">
              {% for g in ["Intel", "AMD", "Nvidia"] %}
              <option value="{{ g }}" {{ 'selected' if g == 'Intel' else '' }}>{{ g }}</option>
              {% endfor %}
            </select>
          </div>
          <div class="field">
            <label for="os">Operating System</label>
            <select id="os" name="os">
              {% for o in ["Windows", "Mac", "Linux / Other"] %}
              <option value="{{ o }}" {{ 'selected' if o == 'Windows' else '' }}>{{ o }}</option>
              {% endfor %}
            </select>
          </div>
        </div>

        <div class="actions">
          <button type="submit" class="run-btn">⚡ Run Valuation Model</button>
          <button type="button" class="reset-btn" onclick="resetForm()">Reset</button>
        </div>
      </form>

      <div class="card">
        <div class="card-title">📊 Price Analytics Metrics</div>
        <div class="metric-box">
          <div class="metric-label">Estimated Valuation (INR)</div>
          <div id="inrVal" class="metric-inr">₹{{ "{:,.2f}".format(initial_inr) }}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">USD Equivalent</div>
          <div id="usdVal" class="metric-usd">${{ "{:,.2f}".format(initial_usd) }} USD</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Execution Mode</div>
          <div id="modeVal" class="metric-mode">{{ initial_mode }}</div>
        </div>
        <div id="specSummary" class="spec-summary"></div>
        {% if not ml_loaded %}
        <div class="note-box">
          ⚠ <strong>Note:</strong> To switch from fallback mode to your trained ML model, place or force-push your pickle file to your repo: <code>git add -f pipe.pkl</code>
        </div>
        {% endif %}
      </div>
    </div>
  </div>

  <script>
    const PRESETS = {
      budget: { company: "Acer", type_name: "Notebook", ram: 8, weight: 1.75, touchscreen: "No", ips: "No", ppi: 141, cpu: "Intel Core i3", hdd: 0, ssd: 256, gpu: "Intel", os: "Windows" },
      gaming: { company: "Asus", type_name: "Gaming", ram: 16, weight: 2.35, touchscreen: "No", ips: "Yes", ppi: 157, cpu: "AMD Ryzen 7", hdd: 0, ssd: 512, gpu: "Nvidia", os: "Windows" },
      ultrabook: { company: "Dell", type_name: "Ultrabook", ram: 16, weight: 1.25, touchscreen: "Yes", ips: "Yes", ppi: 192, cpu: "Intel Core i7", hdd: 0, ssd: 1024, gpu: "Intel", os: "Windows" },
      mac: { company: "Apple", type_name: "Ultrabook", ram: 16, weight: 1.24, touchscreen: "No", ips: "Yes", ppi: 227, cpu: "Apple M1/M2/M3", hdd: 0, ssd: 512, gpu: "Apple" in ["Apple","Intel","AMD","Nvidia"] ? "Intel" : "Intel", os: "Mac" }
    };

    function getSpecs() {
      const fd = new FormData(document.getElementById("valuationForm"));
      return Object.fromEntries(fd.entries());
    }

    function updateSummary(s) {
      document.getElementById("specSummary").textContent =
        `${s.company} ${s.type_name} • ${s.cpu} • ${s.ram}GB RAM • ${s.ssd}GB SSD + ${s.hdd}GB HDD • ${s.gpu} GPU • ${s.weight}kg`;
    }

    async function runPrediction() {
      const specs = getSpecs();
      updateSummary(specs);
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(specs)
      });
      const data = await res.json();
      document.getElementById("inrVal").textContent = `₹${Number(data.inr).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
      document.getElementById("usdVal").textContent = `$${Number(data.usd).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} USD`;
      document.getElementById("modeVal").textContent = data.mode;
    }

    function applyPreset(key) {
      const p = PRESETS[key];
      if (!p) return;
      for (const [k, v] of Object.entries(p)) {
        const el = document.getElementById(k);
        if (el) el.value = v;
      }
      runPrediction();
    }

    function resetForm() {
      document.getElementById("valuationForm").reset();
      runPrediction();
    }

    document.getElementById("valuationForm").addEventListener("submit", (e) => {
      e.preventDefault();
      runPrediction();
    });

    updateSummary(getSpecs());
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    default_specs = {
        "company": "Lenovo",
        "type_name": "Gaming",
        "ram": 12,
        "weight": 1.8,
        "touchscreen": "No",
        "ips": "No",
        "ppi": 141,
        "cpu": "Intel Core i5",
        "hdd": 0,
        "ssd": 256,
        "gpu": "Intel",
        "os": "Windows",
    }
    ml_val = ml_valuation_inr(default_specs)
    if ml_val is not None:
        inr = ml_val
        mode = "Trained ML Pipeline (pipe.pkl)"
        ml_loaded = True
    else:
        inr = rule_based_valuation_inr(default_specs)
        mode = "Rule-Based Fallback"
        ml_loaded = False

    usd = round(inr / USD_TO_INR, 2)
    return render_template_string(
        HTML_TEMPLATE,
        ml_loaded=ml_loaded,
        initial_inr=inr,
        initial_usd=usd,
        initial_mode=mode,
    )


@app.route("/predict", methods=["POST"])
def predict():
    specs = request.get_json(force=True) or {}
    ml_val = ml_valuation_inr(specs)
    if ml_val is not None:
        inr = ml_val
        mode = "Trained ML Pipeline (pipe.pkl)"
    else:
        inr = rule_based_valuation_inr(specs)
        mode = "Rule-Based Fallback"

    usd = round(inr / USD_TO_INR, 2)
    return jsonify({"inr": inr, "usd": usd, "mode": mode})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
