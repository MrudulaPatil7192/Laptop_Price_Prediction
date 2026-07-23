import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Checks for decision_model.pkl or model.pkl in the root directory
MODEL_PATH = os.path.join(BASE_DIR, 'decision_model.pkl')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')

# Exact feature names extracted directly from decision_model.pkl
FEATURE_COLUMNS = [
    'Age',
    'Gender',
    'Region',
    'Occupation',
    'Income'
]

model = None
model_status = "Offline"

# Load model using python's built-in pickle module
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        model_status = "Online"
    except Exception as e:
        model_status = "Error"
else:
    model_status = "Missing"

HTML_LAYOUT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>✨ Decision Classifier AI ✨</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0b0f19;
            --card-bg: rgba(23, 31, 51, 0.78);
            --border: rgba(139, 92, 246, 0.25);
            --accent-pink: #ec4899;
            --accent-purple: #8b5cf6;
            --accent-cyan: #38bdf8;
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

        /* Animated Glowing Background Orbs */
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
            background: rgba(139, 92, 246, 0.22);
            top: -10%;
            left: -10%;
        }
        .orb-2 {
            width: 450px;
            height: 450px;
            background: rgba(236, 72, 153, 0.2);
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
            max-width: 650px;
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
            font-size: 2.1rem;
            font-weight: 800;
            background: linear-gradient(135deg, #c084fc, #f472b6, #38bdf8);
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
            border-color: var(--accent-purple);
            box-shadow: 0 0 12px rgba(139, 92, 246, 0.4);
        }

        .btn-submit {
            grid-column: 1 / -1;
            margin-top: 1rem;
            background: linear-gradient(135deg, var(--accent-purple) 0%, var(--accent-pink) 100%);
            color: #fff;
            border: none;
            padding: 1.1rem;
            border-radius: 14px;
            font-size: 1.05rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 20px rgba(139, 92, 246, 0.4);
        }

        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(139, 92, 246, 0.6);
        }

        .result-card {
            margin-top: 2rem;
            padding: 1.8rem;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.18) 0%, rgba(236, 72, 153, 0.18) 100%);
            border: 1px solid rgba(139, 92, 246, 0.4);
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
            color: #c084fc;
            text-transform: uppercase;
            letter-spacing: 0.1em;
        }

        .prediction-value {
            font-size: 2.5rem;
            font-weight: 800;
            color: #ffffff;
            margin-top: 0.4rem;
            text-transform: uppercase;
            text-shadow: 0 0 25px rgba(139, 92, 246, 0.6);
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
            <h1>✨ Decision Classifier AI ✨</h1>
            <p>Smart Decision Tree Prediction Engine</p>
        </header>

        <form method="POST" action="/" class="form-grid">
            <div class="input-group">
                <label>Age</label>
                <input type="number" name="Age" value="{{ inputs['Age'] if inputs else '30' }}" required>
            </div>

            <div class="input-group">
                <label>Gender (Numerical Encoding)</label>
                <input type="number" name="Gender" value="{{ inputs['Gender'] if inputs else '1' }}" placeholder="e.g., 0 or 1" required>
            </div>

            <div class="input-group">
                <label>Region (Numerical Encoding)</label>
                <input type="number" name="Region" value="{{ inputs['Region'] if inputs else '0' }}" placeholder="e.g., 0, 1, 2" required>
            </div>

            <div class="input-group">
                <label>Occupation (Numerical Encoding)</label>
                <input type="number" name="Occupation" value="{{ inputs['Occupation'] if inputs else '1' }}" placeholder="e.g., 0, 1, 2" required>
            </div>

            <div class="input-group" style="grid-column: 1 / -1;">
                <label>Income</label>
                <input type="number" step="any" name="Income" value="{{ inputs['Income'] if inputs else '50000' }}" required>
            </div>

            <button type="submit" class="btn-submit">
                ✨ Predict Decision ✨
            </button>
        </form>

        {% if error_msg %}
            <div class="error-card">
                {{ error_msg }}
            </div>
        {% endif %}

        {% if prediction_result is not none %}
            <div class="result-card">
                <h3>Predicted Decision Output</h3>
                <div class="prediction-value">{{ prediction_result }}</div>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

def execute_prediction(data_source):
    """Parses numeric input features and queries the DecisionTreeClassifier."""
    if model is None:
        raise ValueError("Model is not loaded. Ensure decision_model.pkl exists in the root directory.")
    
    input_dict = {}
    for col in FEATURE_COLUMNS:
        if col not in data_source:
            raise KeyError(f"Missing required feature: '{col}'")
        input_dict[col] = [float(data_source[col])]

    df_input = pd.DataFrame(input_dict)
    prediction = model.predict(df_input)
    return str(prediction[0])

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_result = None
    error_msg = None
    inputs = None

    if request.method == 'POST':
        inputs = request.form
        try:
            prediction_result = execute_prediction(inputs)
        except Exception as e:
            error_msg = f"Prediction Error: {str(e)}"

    return render_template_string(
        HTML_LAYOUT, 
        model_status=model_status, 
        prediction_result=prediction_result,
        error_msg=error_msg,
        inputs=inputs
    )

@app.route('/predict', methods=['POST'])
def predict_api():
    try:
        data = request.get_json()
        result = execute_prediction(data)
        return jsonify({
            'prediction': result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# WSGI Application Handler for Vercel Serverless Execution
app = app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
