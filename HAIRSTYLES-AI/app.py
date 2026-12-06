
import json
from pathlib import Path
from flask import Flask, render_template, jsonify

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Load hairstyle database
with open(BASE_DIR / "database" / "hairstyles.json", "r", encoding="utf-8") as file:
    hairstyle_data = json.load(file)

# Initial face-shape recommendations
recommendations = {
    "Oval": [
        "French Braid",
        "Beach Waves",
        "High Ponytail",
        "Messy Bun",
        "Half Up Half Down"
    ],
    "Round": [
        "Puff Hair Style",
        "High Ponytail",
        "French Braid",
        "Bouffant Bun",
        "Crown Braid"
    ],
    "Square": [
        "Curls Hair Style",
        "Beach Waves",
        "Low Bun",
        "Side Braid",
        "Waterfall Braid"
    ],
    "Heart": [
        "Low Ponytail",
        "Side Braid",
        "Messy Bun",
        "Fishtail Braid",
        "Half Up Half Down"
    ],
    "Oblong": [
        "Curls Hair Style",
        "Double Bun",
        "Low Bun",
        "Beach Waves",
        "Half Bun"
    ],
    "Diamond": [
        "French Braid",
        "Low Bun",
        "Waterfall Braid",
        "Twisted Bun",
        "Half Up Half Down"
    ]
}

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/recommendations/<face_shape>")
def get_recommendations(face_shape):
    shape = face_shape.strip().title()

    selected_names = recommendations.get(shape, [])

    hairstyle_lookup = {
        item["name"]: item
        for item in hairstyle_data["hairstyles"]
    }

    selected_styles = [
        hairstyle_lookup[name]
        for name in selected_names
        if name in hairstyle_lookup
    ]

    return jsonify({
        "face_shape": shape,
        "hairstyles": selected_styles
    })


if __name__ == "__main__":
    app.run(debug=True)
