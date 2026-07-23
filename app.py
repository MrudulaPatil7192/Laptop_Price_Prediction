import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Resolve base path for Vercel execution context
BASE_DIR = Path(__file__).resolve().parent

# Automatically scan project directory for common pickle/joblib names
POSSIBLE_MODEL_NAMES = [
    "pipe.pkl",
    "laptop_model.pkl",
    "model.pkl",
    "df.pkl",
    "pipe.joblib",
    "laptop_model.joblib",
    "model.joblib"
]

model = None
model_status = "Offline (Fallback Active)"
found_model_path = None

for name in POSSIBLE_MODEL_NAMES:
    candidate = BASE_DIR / name
    if candidate.exists():
        found_model_path = candidate
        break

if found_model_path:
    try:
        if str(found_model_path).endswith('.joblib'):
            import joblib
            model = joblib.load(found_model_path)
        else:
            with open(found_model_path, 'rb') as f:
                model = pickle.load(f)
        model_status = "Online (ML Model Active)"
    except Exception as e:
        model_status = f"Fallback Active (Load Error: {str(e)})"

FEATURE_COLUMNS = [
    'Company', 'TypeName', 'Ram', 'Weight', 'Touchscreen', 
    'Ips', 'Ppi', 'Cpu_brand', 'HDD', 'SSD', 'Gpu_brand', 'Os'
]

NEON_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Laptop Price Analytics | Modern Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-main: #0B0F19;
            --card-bg: #131B2E;
            --card-border: #1E293B;
            --accent-primary: #6366F1;
            --accent-gradient: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
            --accent-cyan: #06B6D4;
            --accent-emerald: #10B981;
            --accent-amber: #F59E0B;
            --text-main: #F8FAFC;
            --text-muted: #94A3B8;
            --input-bg: #0F172A;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; }

        body {
            background-color: var(--bg-main);
            color: var(--text-main);
            min-height: 100vh;
            padding: 2rem 1.5rem;
        }

        .navbar {
            max-width: 1350px;
            margin: 0 auto 2rem auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 1.2rem 1.8rem;
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
        }

        .brand-logo {
            display: flex;
            align-items: center;
            gap: 0.8rem;
            font-weight: 800;
            font-size: 1.3rem;
            background: var(--accent-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .logo-box {
            width: 36px;
            height: 36px;
            background: var(--accent-gradient);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #fff;
            font-size: 1.2rem;
            -webkit-text-fill-color: initial;
        }

        .status-pill {
            padding: 0.4rem 1rem;
            border-radius: 30px;
            font-size: 0.85rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .status-online { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
        .status-offline { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.4); }

        .dashboard-container {
            max-width: 1350px;
            margin: 0 auto;
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 1.8rem;
        }

        @media (max-width: 1024px) {
            .dashboard-container { grid-template-columns: 1fr; }
        }

        .panel {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 20px;
            padding: 2rem;
            box-shadow: 0 15px 35px -15px rgba(0,0,0,0.6);
        }

        .panel-header {
            font-size: 0.9rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--accent-cyan);
            margin-bottom: 1.5rem;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .controls-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 1.2rem;
        }

        .field-group {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }

        .field-group label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-muted);
        }

        .field-group select, .field-group input {
            background: var(--input-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            padding: 0.75rem 1rem;
            color: var(--text-main);
            font-size: 0.95rem;
            outline: none;
            transition: all 0.2s ease;
        }

        .field-group select:focus, .field-group input:focus {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
        }

        .btn-submit {
            grid-column: 1 / -1;
            background: var(--accent-gradient);
            color: #fff;
            border: none;
            padding: 1.1rem;
            border-radius: 12px;
            font-size: 1.05rem;
            font-weight: 700;
            cursor: pointer;
            margin-top: 1rem;
            transition: transform 0.2s, box-shadow 0.2s;
            box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.4);
        }

        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 30px -5px rgba(99, 102, 241, 0.6);
        }

        .kpi-stack {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        .kpi-card {
            background: var(--input-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 1.5rem;
            position: relative;
            overflow: hidden;
        }

        .kpi-card::before {
            content: '';
            position: absolute;
            left: 0; top: 0; bottom: 0;
            width: 5px;
            background: var(--accent-primary);
        }

        .kpi-card.cyan::before { background: var(--accent-cyan); }
        .kpi-card.emerald::before { background: var(--accent-emerald); }

        .kpi-title { font-size: 0.8rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; }
        .kpi-value-main { font-size: 2.5rem; font-weight: 800; color: #fff; margin-top: 0.4rem; }
        .kpi-value-sub { font-size: 1.3rem; font-weight: 700; color: var(--accent-cyan); margin-top: 0.3rem; }

        .warning-banner {
            font-size: 0.82rem;
            color: #FCD34D;
            background: rgba(245, 158, 11, 0.1);
            border: 1px solid rgba(245, 158, 11, 0.3);
            padding: 0.9rem;
            border-radius: 10px;
            line-height: 1.4;
        }
    </style>
</head>
<body>

    <header class="navbar">
        <div class="brand-logo">
            <div class="logo-box">💎</div>
            <span>Valuation AI Engine</span>
        </div>
        <div class="status-pill {% if 'Online' in model_status %}status-online{% else %}status-offline{% endif %}">
            ● {{ model_status }}
        </div>
    </header>

    <main class="dashboard-container">
        <!-- Input Form Slicers -->
        <section class="panel">
            <div class="panel-header">⚙️ Hardware Specifications</div>
            <form method="POST" action="/" class="controls-grid">
                <div class="field-group">
                    <label>Brand / Company</label>
                    <select name="Company">
                        {% for b in ['Dell', 'HP', 'Lenovo', 'Asus', 'Acer', 'Apple', 'MSI', 'Toshiba', 'Samsung'] %}
                            <option value="{{ b }}" {% if inputs and inputs['Company'] == b %}selected{% endif %}>{{ b }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>Type / Category</label>
                    <select name="TypeName">
                        {% for t in ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Netbook'] %}
                            <option value="{{ t }}" {% if inputs and inputs['TypeName'] == t %}selected{% endif %}>{{ t }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>RAM Memory (GB)</label>
                    <select name="Ram">
                        {% for r in [2, 4, 6, 8, 12, 16, 24, 32, 64] %}
                            <option value="{{ r }}" {% if inputs and inputs['Ram'] == r|string %}selected{% elif not inputs and r == 8 %}selected{% endif %}>{{ r }} GB</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>Weight (kg)</label>
                    <input type="number" step="0.1" name="Weight" value="{{ inputs['Weight'] if inputs else '1.8' }}" required>
                </div>

                <div class="field-group">
                    <label>Touchscreen</label>
                    <select name="Touchscreen">
                        <option value="0" {% if inputs and inputs['Touchscreen'] == '0' %}selected{% endif %}>No</option>
                        <option value="1" {% if inputs and inputs['Touchscreen'] == '1' %}selected{% endif %}>Yes</option>
                    </select>
                </div>

                <div class="field-group">
                    <label>IPS Panel</label>
                    <select name="Ips">
                        <option value="0" {% if inputs and inputs['Ips'] == '0' %}selected{% endif %}>No</option>
                        <option value="1" {% if inputs and inputs['Ips'] == '1' %}selected{% endif %}>Yes</option>
                    </select>
                </div>

                <div class="field-group">
                    <label>Display PPI</label>
                    <input type="number" step="any" name="Ppi" value="{{ inputs['Ppi'] if inputs else '141' }}" required>
                </div>

                <div class="field-group">
                    <label>Processor Tier</label>
                    <select name="Cpu_brand">
                        {% for cpu in ['Intel Core i5', 'Intel Core i7', 'Intel Core i3', 'AMD Processor', 'Other Intel Processor'] %}
                            <option value="{{ cpu }}" {% if inputs and inputs['Cpu_brand'] == cpu %}selected{% endif %}>{{ cpu }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>HDD Storage (GB)</label>
                    <select name="HDD">
                        {% for hdd in [0, 128, 256, 512, 1024, 2048] %}
                            <option value="{{ hdd }}" {% if inputs and inputs['HDD'] == hdd|string %}selected{% endif %}>{{ hdd }} GB</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>SSD Storage (GB)</label>
                    <select name="SSD">
                        {% for ssd in [0, 8, 128, 256, 512, 1024] %}
                            <option value="{{ ssd }}" {% if inputs and inputs['SSD'] == ssd|string %}selected{% elif not inputs and ssd == 256 %}selected{% endif %}>{{ ssd }} GB</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>Graphics Vendor</label>
                    <select name="Gpu_brand">
                        {% for gpu in ['Intel', 'Nvidia', 'AMD'] %}
                            <option value="{{ gpu }}" {% if inputs and inputs['Gpu_brand'] == gpu %}selected{% endif %}>{{ gpu }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="field-group">
                    <label>Operating System</label>
                    <select name="Os">
                        {% for os_opt in ['Windows', 'Mac', 'Others/No OS'] %}
                            <option value="{{ os_opt }}" {% if inputs and inputs['Os'] == os_opt %}selected{% endif %}>{{ os_opt }}</option>
                        {% endfor %}
                    </select>
                </div>

                <button type="submit" class="btn-submit">🚀 Run Valuation Model</button>
            </form>
        </section>

        <!-- KPI Output Cards -->
        <section class="panel">
            <div class="panel-header">📊 Price Analytics Metrics</div>
            <div class="kpi-stack">
                <div class="kpi-card">
                    <div class="kpi-title">Estimated Valuation (INR)</div>
                    <div class="kpi-value-main">
                        {% if inr_price is not none %}₹{{ inr_formatted }}{% else %}₹0.00{% endif %}
                    </div>
                </div>

                <div class="kpi-card cyan">
                    <div class="kpi-title">USD Equivalent</div>
                    <div class="kpi-value-sub">
                        {% if usd_price is not none %}${{ "{:,.2f}".format(usd_price) }} USD{% else %}$0.00 USD{% endif %}
                    </div>
                </div>

                <div class="kpi-card emerald">
                    <div class="kpi-title">Execution Mode</div>
                    <div style="font-weight: 700; margin-top: 0.4rem; color: #fff;">
                        {% if fallback_used %}Rule-Based Fallback{% else %}Trained ML Pipeline{% endif %}
                    </div>
                </div>

                {% if fallback_used %}
                    <div class="warning-banner">
                        ⚠️ <strong>Note:</strong> To switch from fallback mode to your trained ML model, force-push your pickle file to GitHub: <code>git add -f pipe.pkl</code>
                    </div>
                {% endif %}
            </div>
        </section>
    </main>

</body>
</html>
"""

def format_inr(amount):
    if amount >= 100000:
        return f"{amount / 100000:.2f} Lakhs"
    return f"{amount:,.2f}"

def fallback_heuristic(data):
    base = 25000.0
    ram = int(data.get('Ram', 8))
    ssd = int(data.get('SSD', 256))
    hdd = int(data.get('HDD', 0))
    touch = int(data.get('Touchscreen', 0))
    ips = int(data.get('Ips', 0))
    brand = str(data.get('Company', 'Dell'))
    cpu = str(data.get('Cpu_brand', 'Intel Core i5'))

    base += ram * 2200 + ssd * 60 + hdd * 15
    if touch: base += 8000
    if ips: base += 4000
    if brand == 'Apple': base += 35000
    if 'i7' in cpu: base += 15000
    return base

def calculate_prediction(data):
    fallback_used = False
    if model is None:
        inr_val = fallback_heuristic(data)
        fallback_used = True
    else:
        input_dict = {}
        for col in FEATURE_COLUMNS:
            val = data[col]
            if col in ['Ram', 'HDD', 'SSD', 'Touchscreen', 'Ips']:
                input_dict[col] = [int(val)]
            elif col in ['Weight', 'Ppi']:
                input_dict[col] = [float(val)]
            else:
                input_dict[col] = [str(val)]

        df_input = pd.DataFrame(input_dict)
        pred = model.predict(df_input)[0]
        inr_val = float(pred)
        if inr_val < 25:
            inr_val = float(np.exp(inr_val))

    inr_val = max(0.0, inr_val)
    usd_val = inr_val / 83.50
    return inr_val, format_inr(inr_val), usd_val, fallback_used

@app.route('/', methods=['GET', 'POST'])
def home():
    inr_price, inr_formatted, usd_price = None, None, None
    fallback_used = False
    inputs = None

    if request.method == 'POST':
        inputs = request.form
        inr_price, inr_formatted, usd_price, fallback_used = calculate_prediction(inputs)

    return render_template_string(
        NEON_HTML,
        model_status=model_status,
        inr_price=inr_price,
        inr_formatted=inr_formatted,
        usd_price=usd_price,
        fallback_used=fallback_used,
        inputs=inputs
    )

app = app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
