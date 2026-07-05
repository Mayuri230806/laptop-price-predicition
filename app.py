from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load Model
model = joblib.load(r"Model/laptop_model.lb")


# ---------------- Home ----------------
@app.route("/")
def home():
    return render_template("info.html")


# ---------------- About ----------------
@app.route("/about")
def about():
    return render_template("about.html")


# ---------------- Contact ----------------
@app.route("/contact")
def contact():
    return render_template("contact.html")


# ---------------- Prediction Form ----------------
@app.route("/basic")
def basic():
    return render_template("basic.html")


@app.route("/rules")
def rules():
    return render_template("rules.html")

# ---------------- Predict ----------------
@app.route("/predict", methods=["POST"])
def predict():

    try:

        company = request.form["Company"]
        typename = request.form["TypeName"]
        inches = float(request.form["Inches"])
        screen = request.form["ScreenResolution"]
        cpu = request.form["Cpu"]
        ram = int(request.form["Ram"])
        memory = request.form["Memory"]
        gpu = request.form["Gpu"]
        opsys = request.form["OpSys"]
        weight = float(request.form["Weight"])

        data = pd.DataFrame([{
            "Company": company,
            "TypeName": typename,
            "Inches": inches,
            "ScreenResolution": screen,
            "Cpu": cpu,
            "Ram": ram,
            "Memory": memory,
            "Gpu": gpu,
            "OpSys": opsys,
            "Weight": weight
        }])

        # Temporary Encoding
        categorical = [
            "Company",
            "TypeName",
            "ScreenResolution",
            "Cpu",
            "Memory",
            "Gpu",
            "OpSys"
        ]

        for col in categorical:
            data[col] = data[col].astype("category").cat.codes

        prediction = model.predict(data)[0]

        return render_template(
            "output.html",
            prediction=round(float(prediction), 2)
        )

    except Exception as e:
        return f"<h2>Error :</h2><br>{e}"


if __name__ == "__main__":
    app.run(debug=True)