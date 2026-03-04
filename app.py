from flask import Flask, render_template, request, redirect, session
import pickle
import numpy as np
import sqlite3
from datetime import datetime

app = Flask(__name__)
app.secret_key = "supersecretkey123"   # Required for login session

# Load trained model
model = pickle.load(open("models/risk_model.pkl", "rb"))

# -------------------- DATABASE INIT --------------------
def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            income INTEGER,
            loan_amount INTEGER,
            probability REAL,
            risk TEXT,
            date TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# -------------------- LOGIN ROUTE --------------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == "admin" and password == "admin123":
            session["user"] = username
            return redirect("/predict")
        else:
            return render_template("login.html", error="Invalid Credentials")

    return render_template("login.html")



# -------------------- PREDICTION PAGE --------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        try:
            age = int(request.form.get("age"))
            income = int(request.form.get("income"))
            loan_amount = int(request.form.get("loan_amount"))
            loan_duration = int(request.form.get("loan_duration"))
            credit_history = int(request.form.get("credit_history"))
            employment_type = int(request.form.get("employment_type"))

            features = np.array([[age, income, loan_amount, loan_duration,
                                  credit_history, employment_type]])

            prediction = model.predict(features)[0]
            probability = float(np.max(model.predict_proba(features)) * 100)

            # Risk Level Logic
            if probability < 40:
                risk_level = "Low Risk"
            elif probability < 70:
                risk_level = "Medium Risk"
            else:
                risk_level = "High Risk"

            # Save to database
            conn = sqlite3.connect("database.db")
            c = conn.cursor()
            c.execute("""
                INSERT INTO predictions(age, income, loan_amount, probability, risk, date)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (age, income, loan_amount, probability, risk_level, datetime.now()))
            conn.commit()
            conn.close()

            return render_template("result.html",
                                   probability=round(probability, 2),
                                   risk_level=risk_level)

        except Exception as e:
            return f"Error occurred: {e}"

    return render_template("index.html")


# -------------------- DASHBOARD --------------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT * FROM predictions ORDER BY id DESC")
    data = c.fetchall()
    conn.close()

    return render_template("dashboard.html", data=data)


# -------------------- LOGOUT --------------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app.run(debug=True)