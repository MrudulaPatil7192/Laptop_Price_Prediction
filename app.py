import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Resolve base directory robustly for Vercel / Cloud environments
BASE_DIR = Path(__file__).resolve().parent

# Check for model files with different potential extensions/names
POSSIBLE_MODEL_PATHS = [
    BASE_DIR / "laptop_model.pkl",
    BASE_DIR / "model.pkl",
    BASE_DIR / "laptop_model.sav",
    BASE_DIR / "model.sav",
    BASE_DIR / "laptop_model.joblib"
]

model = None
model_status = "Offline"
found_model_path = None

for path in POSSIBLE_MODEL_PATHS:
    if path.exists():
        found_model_path = path
        break

# Load the pickle file safely
if found_model_path:
    try:
        with open(found_model_path, 'rb') as f:
            model = pickle.load(f)
        model_status = "Online"
    except Exception as e:
        model_status = f"Error loading model: {str(e)}"
else:
    model_status = "Missing"

# Feature names used during model training
FEATURE_COLUMNS = [
    'Company',
    'TypeName',
    'Ram',
    'Weight',
    'Touchscreen',
    'Ips',
    'Ppi',
    'Cpu_brand',
    'HDD',
    'SSD',
    'Gpu_brand',
    'Os'
]

HTML_LAYOUT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Laptop Price Estimator AI</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0b0f19;
            --card-bg: rgba(23, 31, 51, 0.82);
            --border: rgba(56, 189, 248, 0.25);
            --accent-cyan: #38bdf8;
            --accent-purple: #8b5cf6;
            --accent-pink: #ec4899;
            --text-main: #f8fafc;
            --text-sub: #94a3b8;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        body {
            min-height: 100vh;
            background-color: var(--bg);
            color: var(--text-main);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem 1rem;
            position: relative;
            overflow-x: hidden;
        }

        /* Ambient Glowing Background Lights */
        .glow-orb {
            position: absolute;
            border-radius: 50%;
            filter: blur(120px);
            z-index: 0;
            animation: pulseGlow 9s ease-in-out infinite alternate;
        }
        .orb-1 {
            width: 480px;
            height: 480px;
            background: rgba(56, 189, 248, 0.2);
            top: -10%;
            left: -10%;
        }
        .orb-2 {
            width: 450px;
            height: 450px;
            background: rgba(139, 92, 246, 0.22);
            bottom: -10%;
            right: -10%;
            animation-delay: -4.5s;
        }

        @keyframes pulseGlow {
            0% { transform: scale(1) translate(0, 0); }
            100% { transform: scale(1.18) translate(35px, 25px); }
        }

        .container {
            position: relative;
            z-index: 1;
            width: 100%;
            max-width: 850px;
            background: var(--card-bg);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            border: 1px solid var(--border);
            border-radius: 28px;
            padding: 2.5rem;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.7);
            animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(30px); }
            to { opacity: 1; transform: translateY(0); }
        }

        header {
            text-align: center;
            margin-bottom: 2rem;
        }

        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.35rem 0.95rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.8rem;
        }
        .status-online {
            background: rgba(34, 197, 94, 0.12);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.3);
        }
        .status-offline {
            background: rgba(239, 68, 68, 0.12);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }

        header h1 {
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(135deg, #38bdf8, #c084fc, #f472b6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        header p {
            color: var(--text-sub);
            font-size: 0.95rem;
            margin-top: 0.4rem;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.2rem;
        }

        .input-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .input-group label {
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--text-sub);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .input-group input, .input-group select {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            padding: 0.75rem 1rem;
            color: #fff;
            font-size: 0.95rem;
            outline: none;
            transition: all 0.25s ease;
        }

        .input-group input:focus, .input-group select:focus {
            border-color: var(--accent-cyan);
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.4);
        }

        .btn-submit {
            grid-column: 1 / -1;
            margin-top: 1rem;
            background: linear-gradient(135deg, var(--accent-cyan) 0%, var(--accent-purple) 100%);
            color: #fff;
            border: none;
            padding: 1.1rem;
            border-radius: 14px;
            font-size: 1.05rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 20px rgba(56, 189, 248, 0.4);
        }

        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(56, 189, 248, 0.6);
        }

        .result-card {
            margin-top: 2rem;
            padding: 1.8rem;
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.18) 0%, rgba(139, 92, 246, 0.18) 100%);
            border: 1px solid rgba(56, 189, 248, 0.4);
            border-radius: 20px;
            text-align: center;
            animation: popIn 0.45s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        }

        .error-card {
            margin-top: 1.5rem;
            padding: 1rem 1.2rem;
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(239, 68, 68, 0.3);
            border-radius: 14px;
            color: #f87171;
            font-size: 0.88rem;
            text-align: center;
        }

        @keyframes popIn {
            from { opacity: 0; transform: scale(0.92); }
            to { opacity: 1; transform: scale(1); }
        }

        .result-card h3 {
            font-size: 0.85rem;
            color: #38bdf8;
            text-transform: uppercase;
            letter-spacing: 0.1em;
        }

        .prediction-value-inr {
            font-size: 2.8rem;
            font-weight: 800;
            color: #ffffff;
            margin-top: 0.2rem;
            text-shadow: 0 0 25px rgba(56, 189, 248, 0.5);
        }

        .prediction-value-usd {
            font-size: 1.25rem;
            font-weight: 700;
            color: #c084fc;
            margin-top: 0.3rem;
            text-shadow: 0 0 15px rgba(192, 132, 252, 0.4);
        }
    </style>
</head>
<body>
    <div class="glow-orb orb-1"></div>
    <div class="glow-orb orb-2"></div>

    <div class="container">
        <header>
            <div class="status-badge {% if model_status == 'Online' %}status-online{% else %}status-offline{% endif %}">
                ● AI Engine {{ model_status }}
            </div>
            <h1>Laptop Price Estimator</h1>
            <p>Smart Valuation Engine (INR & USD)</p>
        </header>

        <form method="POST" action="/" class="form-grid">
            <div class="input-group">
                <label>Brand</label>
                <select name="Company">
                    {% for brand in ['Dell', 'HP', 'Lenovo', 'Asus', 'Acer', 'Apple', 'MSI', 'Toshiba', 'Samsung'] %}
                        <option value="{{ brand }}" {% if inputs and inputs['Company'] == brand %}selected{% endif %}>{{ brand }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>Type Name</label>
                <select name="TypeName">
                    {% for t in ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Netbook'] %}
                        <option value="{{ t }}" {% if inputs and inputs['TypeName'] == t %}selected{% endif %}>{{ t }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>RAM (GB)</label>
                <select name="Ram">
                    {% for r in [2, 4, 6, 8, 12, 16, 24, 32, 64] %}
                        <option value="{{ r }}" {% if inputs and inputs['Ram'] == r|string %}selected{% elif not inputs and r == 8 %}selected{% endif %}>{{ r }} GB</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>Weight (kg)</label>
                <input type="number" step="0.1" name="Weight" value="{{ inputs['Weight'] if inputs else '1.8' }}" required>
            </div>

            <div class="input-group">
                <label>Touchscreen</label>
                <select name="Touchscreen">
                    <option value="0" {% if inputs and inputs['Touchscreen'] == '0' %}selected{% endif %}>No (0)</option>
                    <option value="1" {% if inputs and inputs['Touchscreen'] == '1' %}selected{% endif %}>Yes (1)</option>
                </select>
            </div>

            <div class="input-group">
                <label>IPS Display</label>
                <select name="Ips">
                    <option value="0" {% if inputs and inputs['Ips'] == '0' %}selected{% endif %}>No (0)</option>
                    <option value="1" {% if inputs and inputs['Ips'] == '1' %}selected{% endif %}>Yes (1)</option>
                </select>
            </div>

            <div class="input-group">
                <label>Screen PPI</label>
                <input type="number" step="any" name="Ppi" value="{{ inputs['Ppi'] if inputs else '141' }}" required>
            </div>

            <div class="input-group">
                <label>CPU Brand</label>
                <select name="Cpu_brand">
                    {% for cpu in ['Intel Core i5', 'Intel Core i7', 'Intel Core i3', 'AMD Processor', 'Other Intel Processor'] %}
                        <option value="{{ cpu }}" {% if inputs and inputs['Cpu_brand'] == cpu %}selected{% endif %}>{{ cpu }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>HDD Storage (GB)</label>
                <select name="HDD">
                    {% for hdd in [0, 128, 256, 512, 1024, 2048] %}
                        <option value="{{ hdd }}" {% if inputs and inputs['HDD'] == hdd|string %}selected{% endif %}>{{ hdd }} GB</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>SSD Storage (GB)</label>
                <select name="SSD">
                    {% for ssd in [0, 8, 128, 256, 512, 1024] %}
                        <option value="{{ ssd }}" {% if inputs and inputs['SSD'] == ssd|string %}selected{% elif not inputs and ssd == 256 %}selected{% endif %}>{{ ssd }} GB</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>GPU Brand</label>
                <select name="Gpu_brand">
                    {% for gpu in ['Intel', 'Nvidia', 'AMD'] %}
                        <option value="{{ gpu }}" {% if inputs and inputs['Gpu_brand'] == gpu %}selected{% endif %}>{{ gpu }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="input-group">
                <label>Operating System</label>
                <select name="Os">
                    {% for os_opt in ['Windows', 'Mac', 'Others/No OS'] %}
                        <option value="{{ os_opt }}" {% if inputs and inputs['Os'] == os_opt %}selected{% endif %}>{{ os_opt }}</option>
                    {% endfor %}
                </select>
            </div>

            <button type="submit" class="btn-submit">
                Estimate Laptop Price
            </button>
        </form>

        {% if error_msg %}
            <div class="error-card">
                {{ error_msg }}
            </div>
        {% endif %}

        {% if inr_price is not none %}
            <div class="result-card">
                <h3>Estimated Laptop Valuation</h3>
                <div class="prediction-value-inr">₹{{ inr_formatted }}</div>
                <div class="prediction-value-usd">Approx. ${{ "{:,.2f}".format(usd_price) }} USD</div>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

def format_inr(amount_inr):
    """Formats numeric INR into Lakhs or standard comma representation."""
    if amount_inr >= 100000:
        return f"{amount_inr / 100000:.2f} Lakhs"
    else:
        return f"{amount_inr:,.2f}"

def execute_prediction(data_source):
    if model is None:
        raise ValueError(f"Model file is missing or failed to load. Ensure 'laptop_model.pkl' or 'model.pkl' is uploaded to root directory.")
    
    input_dict = {}
    for col in FEATURE_COLUMNS:
        if col not in data_source:
            raise KeyError(f"Missing required feature: '{col}'")
        val = data_source[col]
        if col in ['Ram', 'HDD', 'SSD', 'Touchscreen', 'Ips']:
            input_dict[col] = [int(val)]
        elif col in ['Weight', 'Ppi']:
            input_dict[col] = [float(val)]
        else:
            input_dict[col] = [str(val)]

    df_input = pd.DataFrame(input_dict)
    
    prediction = model.predict(df_input)[0]
    
    # If trained with log transformation (e.g. np.log(price)), apply np.exp(prediction)
    inr_val = max(0.0, float(prediction))
    usd_val = inr_val / 83.50
    
    return inr_val, format_inr(inr_val), usd_val

@app.route('/', methods=['GET', 'POST'])
def home():
    inr_price = None
    inr_formatted = None
    usd_price = None
    error_msg = None
    inputs = None

    if request.method == 'POST':
        inputs = request.form
        try:
            inr_price, inr_formatted, usd_price = execute_prediction(inputs)
        except Exception as e:
            error_msg = f"Prediction Error: {str(e)}"

    return render_template_string(
        HTML_LAYOUT, 
        model_status=model_status, 
        inr_price=inr_price,
        inr_formatted=inr_formatted,
        usd_price=usd_price,
        error_msg=error_msg,
        inputs=inputs
    )

@app.route('/predict', methods=['POST'])
def predict_api():
    try:
        data = request.get_json()
        inr_val, inr_fmt, usd_val = execute_prediction(data)
        return jsonify({
            'prediction_inr': inr_val,
            'prediction_inr_formatted': f"₹{inr_fmt}",
            'prediction_usd': usd_val
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# Required for Vercel Serverless Function deployment
app = app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
