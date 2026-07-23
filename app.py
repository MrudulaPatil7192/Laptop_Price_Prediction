import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Resolve base path for Vercel execution context
BASE_DIR = Path(__file__).resolve().parent

# Automatically detect model files in the project directory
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
load_error_details = ""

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
        model_status = "Fallback Active (Error loading pickle)"
        load_error_details = str(e)

FEATURE_COLUMNS = [
    'Company', 'TypeName', 'Ram', 'Weight', 'Touchscreen', 
    'Ips', 'Ppi', 'Cpu_brand', 'HDD', 'SSD', 'Gpu_brand', 'Os'
]

POWER_BI_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Laptop Valuation Dashboard | Power BI AI Edition</title>
    <link href="https://fonts.googleapis.com/css2?family=Segoe+UI:wght@400;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --pbi-bg: #111827;
            --pbi-card: #1f2937;
            --pbi-card-accent: #374151;
            --pbi-yellow: #f2c811;
            --pbi-cyan: #00d8d6;
            --pbi-blue: #2563eb;
            --pbi-green: #10b981;
            --pbi-red: #ef4444;
            --text-primary: #f9fafb;
            --text-secondary: #9ca3af;
            --border-color: #374151;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', -apple-system, sans-serif; }

        body {
            background-color: var(--pbi-bg);
            color: var(--text-primary);
            min-height: 100vh;
            padding: 1.5rem;
        }

        /* Power BI Top Navigation Bar */
        .pbi-navbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #111827;
            border-bottom: 2px solid var(--pbi-yellow);
            padding: 0.75rem 1.5rem;
            margin-bottom: 1.5rem;
            border-radius: 8px;
        }

        .pbi-title {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            font-size: 1.25rem;
            font-weight: 700;
        }

        .pbi-logo-icon {
            width: 28px;
            height: 28px;
            background: var(--pbi-yellow);
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #000;
            font-weight: 900;
            font-size: 0.9rem;
        }

        .status-pill {
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }

        .status-online { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid var(--pbi-green); }
        .status-offline { background: rgba(242, 200, 17, 0.2); color: var(--pbi-yellow); border: 1px solid var(--pbi-yellow); }

        /* Dashboard Grid Layout */
        .dashboard-grid {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 1.5rem;
            max-width: 1400px;
            margin: 0 auto;
        }

        @media (max-width: 1024px) {
            .dashboard-grid { grid-template-columns: 1fr; }
        }

        .pbi-panel {
            background: var(--pbi-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
        }

        .panel-header {
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            margin-bottom: 1.25rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Power BI Form Grid Controls */
        .controls-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.25rem;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .form-group label {
            font-size: 0.8rem;
            color: var(--text-secondary);
            font-weight: 600;
        }

        .form-group select, .form-group input {
            background: #111827;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 0.65rem 0.85rem;
            color: var(--text-primary);
            font-size: 0.9rem;
            outline: none;
            transition: border-color 0.2s;
        }

        .form-group select:focus, .form-group input:focus {
            border-color: var(--pbi-yellow);
        }

        .btn-predict {
            grid-column: 1 / -1;
            background: linear-gradient(90deg, #f2c811 0%, #eab308 100%);
            color: #000;
            border: none;
            padding: 0.9rem;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 700;
            cursor: pointer;
            margin-top: 1rem;
            transition: transform 0.1s, filter 0.2s;
        }

        .btn-predict:hover {
            filter: brightness(1.1);
            transform: translateY(-1px);
        }

        /* Power BI Analytics Right Panel */
        .kpi-container {
            display: flex;
            flex-direction: column;
            gap: 1.25rem;
            height: 100%;
        }

        .kpi-card {
            background: #111827;
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 1.25rem;
            position: relative;
            overflow: hidden;
        }

        .kpi-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; bottom: 0;
            width: 4px;
            background: var(--pbi-yellow);
        }

        .kpi-card.blue::before { background: var(--pbi-cyan); }
        .kpi-card.green::before { background: var(--pbi-green); }

        .kpi-title { font-size: 0.75rem; color: var(--text-secondary); text-transform: uppercase; }
        .kpi-value-main { font-size: 2.2rem; font-weight: 800; color: #fff; margin: 0.2rem 0; }
        .kpi-value-sub { font-size: 1.1rem; font-weight: 600; color: var(--pbi-cyan); }

        .spec-bar {
            margin-top: 0.8rem;
            background: #374151;
            height: 6px;
            border-radius: 3px;
            overflow: hidden;
        }

        .spec-progress {
            height: 100%;
            background: var(--pbi-yellow);
        }

        .info-note {
            font-size: 0.8rem;
            color: var(--pbi-yellow);
            background: rgba(242, 200, 17, 0.1);
            padding: 0.75rem;
            border-radius: 6px;
            border: 1px solid rgba(242, 200, 17, 0.3);
            margin-top: 1rem;
        }
    </style>
</head>
<body>

    <nav class="pbi-navbar">
        <div class="pbi-title">
            <div class="pbi-logo-icon">📊</div>
            <span>Laptop Valuation Dashboard</span>
        </div>
        <div class="status-pill {% if 'Online' in model_status %}status-online{% else %}status-offline{% endif %}">
            ● Engine: {{ model_status }}
        </div>
    </nav>

    <div class="dashboard-grid">
        <!-- Left Panel: Form Slicers -->
        <div class="pbi-panel">
            <div class="panel-header">⚙️ Hardware Feature Slicers</div>
            <form method="POST" action="/" class="controls-grid">
                <div class="form-group">
                    <label>Company / Brand</label>
                    <select name="Company">
                        {% for b in ['Dell', 'HP', 'Lenovo', 'Asus', 'Acer', 'Apple', 'MSI', 'Toshiba', 'Samsung'] %}
                            <option value="{{ b }}" {% if inputs and inputs['Company'] == b %}selected{% endif %}>{{ b }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>Category Type</label>
                    <select name="TypeName">
                        {% for t in ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Netbook'] %}
                            <option value="{{ t }}" {% if inputs and inputs['TypeName'] == t %}selected{% endif %}>{{ t }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>RAM (GB)</label>
                    <select name="Ram">
                        {% for r in [2, 4, 6, 8, 12, 16, 24, 32, 64] %}
                            <option value="{{ r }}" {% if inputs and inputs['Ram'] == r|string %}selected{% elif not inputs and r == 8 %}selected{% endif %}>{{ r }} GB</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>Weight (kg)</label>
                    <input type="number" step="0.1" name="Weight" value="{{ inputs['Weight'] if inputs else '1.8' }}" required>
                </div>

                <div class="form-group">
                    <label>Touchscreen</label>
                    <select name="Touchscreen">
                        <option value="0" {% if inputs and inputs['Touchscreen'] == '0' %}selected{% endif %}>No</option>
                        <option value="1" {% if inputs and inputs['Touchscreen'] == '1' %}selected{% endif %}>Yes</option>
                    </select>
                </div>

                <div class="form-group">
                    <label>IPS Panel</label>
                    <select name="Ips">
                        <option value="0" {% if inputs and inputs['Ips'] == '0' %}selected{% endif %}>No</option>
                        <option value="1" {% if inputs and inputs['Ips'] == '1' %}selected{% endif %}>Yes</option>
                    </select>
                </div>

                <div class="form-group">
                    <label>Screen PPI</label>
                    <input type="number" step="any" name="Ppi" value="{{ inputs['Ppi'] if inputs else '141' }}" required>
                </div>

                <div class="form-group">
                    <label>CPU Series</label>
                    <select name="Cpu_brand">
                        {% for cpu in ['Intel Core i5', 'Intel Core i7', 'Intel Core i3', 'AMD Processor', 'Other Intel Processor'] %}
                            <option value="{{ cpu }}" {% if inputs and inputs['Cpu_brand'] == cpu %}selected{% endif %}>{{ cpu }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>HDD Storage (GB)</label>
                    <select name="HDD">
                        {% for hdd in [0, 128, 256, 512, 1024, 2048] %}
                            <option value="{{ hdd }}" {% if inputs and inputs['HDD'] == hdd|string %}selected{% endif %}>{{ hdd }} GB</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>SSD Storage (GB)</label>
                    <select name="SSD">
                        {% for ssd in [0, 8, 128, 256, 512, 1024] %}
                            <option value="{{ ssd }}" {% if inputs and inputs['SSD'] == ssd|string %}selected{% elif not inputs and ssd == 256 %}selected{% endif %}>{{ ssd }} GB</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>GPU Vendor</label>
                    <select name="Gpu_brand">
                        {% for gpu in ['Intel', 'Nvidia', 'AMD'] %}
                            <option value="{{ gpu }}" {% if inputs and inputs['Gpu_brand'] == gpu %}selected{% endif %}>{{ gpu }}</option>
                        {% endfor %}
                    </select>
                </div>

                <div class="form-group">
                    <label>Operating System</label>
                    <select name="Os">
                        {% for os_opt in ['Windows', 'Mac', 'Others/No OS'] %}
                            <option value="{{ os_opt }}" {% if inputs and inputs['Os'] == os_opt %}selected{% endif %}>{{ os_opt }}</option>
                        {% endfor %}
                    </select>
                </div>

                <button type="submit" class="btn-predict">⚡ Calculate Valuation Matrix</button>
            </form>
        </div>

        <!-- Right Panel: Power BI KPI Analytics Cards -->
        <div class="pbi-panel">
            <div class="panel-header">📈 Valuation Analytics</div>
            <div class="kpi-container">
                <div class="kpi-card">
                    <div class="kpi-title">Estimated Valuation (INR)</div>
                    <div class="kpi-value-main">
                        {% if inr_price is not none %}₹{{ inr_formatted }}{% else %}₹0.00{% endif %}
                    </div>
                    <div class="spec-bar"><div class="spec-progress" style="width: 75%;"></div></div>
                </div>

                <div class="kpi-card blue">
                    <div class="kpi-title">Global Price Equivalent (USD)</div>
                    <div class="kpi-value-sub">
                        {% if usd_price is not none %}${{ "{:,.2f}".format(usd_price) }} USD{% else %}$0.00 USD{% endif %}
                    </div>
                </div>

                <div class="kpi-card green">
                    <div class="kpi-title">System Status</div>
                    <div style="font-weight: 700; margin-top: 0.4rem; color: #fff;">
                        {% if fallback_used %}Rule-Based Engine Active{% else %}ML Model Active{% endif %}
                    </div>
                </div>

                {% if fallback_used %}
                    <div class="info-note">
                        ⚠️ <strong>Model file notice:</strong> Run <code>git add -f pipe.pkl</code> and push to GitHub to connect your trained ML model file.
                    </div>
                {% endif %}
            </div>
        </div>
    </div>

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
        POWER_BI_HTML,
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
