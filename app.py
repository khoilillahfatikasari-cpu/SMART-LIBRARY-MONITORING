from flask import Flask, render_template, jsonify
from pathlib import Path
import json

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "monitoring_data.json"


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/monitoring")
def monitoring():
    if DATA_FILE.exists():
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

            return jsonify(data)

        except (OSError, json.JSONDecodeError):
            pass

    return jsonify({
        "kursi_terisi": None,
        "kursi_kosong": None,
        "jumlah_pengunjung": None,
        "okupansi": None,
        "status": "BELUM ADA DATA",
        "monitoring_active": False
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)