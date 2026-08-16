from flask import Flask, render_template_string, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# -----------------------------
# Model from p1(8).py
# -----------------------------
data = {
    "Income": [25000, 30000, 45000, 50000, 60000, 70000, 80000, 90000,
               28000, 35000, 48000, 55000, 65000, 75000, 85000, 95000],
    "Credit_Score": [520, 580, 650, 680, 720, 750, 780, 820,
                     540, 600, 670, 700, 730, 760, 800, 830],
    "Debt": [20000, 25000, 15000, 18000, 12000, 10000, 8000, 5000,
             22000, 20000, 16000, 14000, 11000, 9000, 7000, 4000],
    "Loan_Amount": [250000, 300000, 200000, 250000, 300000, 350000, 400000, 450000,
                    280000, 300000, 250000, 300000, 350000, 400000, 450000, 500000],
    # 0 = High Risk, 1 = Low Risk
    "Credit_Risk": [0, 0, 1, 1, 1, 1, 1, 1,
                    0, 0, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)
X = df[["Income", "Credit_Score", "Debt", "Loan_Amount"]]
y = df["Credit_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))


HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Credit Risk Predictor</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #f4f7fb;
            color: #172033;
        }
        .container {
            width: min(900px, 92%);
            margin: 45px auto;
        }
        .header {
            background: #172033;
            color: white;
            padding: 30px;
            border-radius: 18px 18px 0 0;
        }
        .header h1 { margin: 0 0 8px; }
        .header p { margin: 0; color: #cbd5e1; }
        .card {
            background: white;
            padding: 30px;
            border-radius: 0 0 18px 18px;
            box-shadow: 0 8px 30px rgba(0,0,0,.08);
        }
        .accuracy {
            background: #eef6ff;
            border: 1px solid #cfe5ff;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 25px;
        }
        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 18px;
        }
        label {
            display: block;
            font-weight: bold;
            margin-bottom: 7px;
        }
        input {
            width: 100%;
            padding: 13px;
            border: 1px solid #ccd4df;
            border-radius: 9px;
            font-size: 15px;
        }
        button {
            width: 100%;
            margin-top: 22px;
            padding: 14px;
            border: 0;
            border-radius: 9px;
            background: #2563eb;
            color: white;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
        }
        button:hover { background: #1d4ed8; }
        .result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            font-size: 22px;
            font-weight: bold;
        }
        .low {
            background: #dcfce7;
            color: #166534;
        }
        .high {
            background: #fee2e2;
            color: #991b1b;
        }
        .hint {
            color: #667085;
            font-size: 13px;
            margin-top: 18px;
        }
        @media (max-width: 650px) {
            .grid { grid-template-columns: 1fr; }
            .container { margin: 20px auto; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>Credit Risk Predictor</h1>
        <p>Logistic Regression based credit-risk prediction</p>
    </div>

    <div class="card">
        <div class="accuracy">
            <strong>Model Accuracy:</strong> {{ "%.2f"|format(accuracy) }}
        </div>

        <form method="POST">
            <div class="grid">
                <div>
                    <label>Annual Income (₹)</label>
                    <input type="number" name="income" min="0" step="1"
                           value="{{ values.income if values else 55000 }}" required>
                </div>

                <div>
                    <label>Credit Score</label>
                    <input type="number" name="credit_score" min="300" max="900" step="1"
                           value="{{ values.credit_score if values else 710 }}" required>
                </div>

                <div>
                    <label>Debt (₹)</label>
                    <input type="number" name="debt" min="0" step="1"
                           value="{{ values.debt if values else 15000 }}" required>
                </div>

                <div>
                    <label>Loan Amount (₹)</label>
                    <input type="number" name="loan_amount" min="0" step="1"
                           value="{{ values.loan_amount if values else 300000 }}" required>
                </div>
            </div>

            <button type="submit">Predict Credit Risk</button>
        </form>

        {% if result %}
            <div class="result {{ 'low' if prediction == 1 else 'high' }}">
                {{ result }}
            </div>
        {% endif %}

        <div class="hint">
            Note: This demo uses the sample dataset contained in the original Python program.
        </div>
    </div>
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    prediction = None
    values = None

    if request.method == "POST":
        values = {
            "income": request.form["income"],
            "credit_score": request.form["credit_score"],
            "debt": request.form["debt"],
            "loan_amount": request.form["loan_amount"]
        }

        new_customer = pd.DataFrame({
            "Income": [float(values["income"])],
            "Credit_Score": [float(values["credit_score"])],
            "Debt": [float(values["debt"])],
            "Loan_Amount": [float(values["loan_amount"])]
        })

        prediction = int(model.predict(new_customer)[0])

        if prediction == 1:
            result = "LOW RISK ✅"
        else:
            result = "HIGH RISK ⚠️"

    return render_template_string(
        HTML,
        accuracy=accuracy,
        result=result,
        prediction=prediction,
        values=values
    )

if __name__ == "__main__":
    app.run(debug=True)
