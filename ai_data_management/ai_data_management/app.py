"""Web interface:  python app.py   then open http://127.0.0.1:5000"""
import os
import uuid
import pandas as pd
from flask import Flask, render_template, request, send_file, redirect, flash
from data_manager import run_pipeline

app = Flask(__name__)
app.secret_key = "change-me"
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"):
        flash("Please upload a valid .csv file.")
        return redirect("/")
    try:
        df = pd.read_csv(f)
        k = int(request.form.get("k", 3))
        result = run_pipeline(df, k=k)
    except Exception as e:
        flash(f"Could not process file: {e}")
        return redirect("/")

    name = f"cleaned_{uuid.uuid4().hex[:8]}.csv"
    result["data"].to_csv(os.path.join(OUT, name), index=False)
    preview = result["data"].head(15).to_html(classes="table", index=False)
    return render_template("result.html", r=result, preview=preview, filename=name)


@app.route("/download/<name>")
def download(name):
    path = os.path.join(OUT, os.path.basename(name))
    if not os.path.exists(path):
        return "File not found", 404
    return send_file(path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
