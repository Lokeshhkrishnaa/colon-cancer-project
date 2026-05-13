from flask import Flask, render_template, request, jsonify
import os
import base64
import uuid

from predict import predict

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/model_selection")
def model_selection():
    return render_template("model_selection.html")


@app.route("/model_comparison")
def model_comparison():
    return render_template("model_comparison.html")


@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/prediction")
def prediction():
    model = request.args.get("model")
    return render_template("prediction.html", model=model)


@app.route("/chart")
def chart():
    return render_template("chart.html")


@app.route("/submit", methods=["POST"])
def submit():

    data = request.get_json()

    image_data = data["image"]
    model_name = data["model"]

    header, encoded = image_data.split(",", 1)

    image_bytes = base64.b64decode(encoded)

    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    with open(filepath, "wb") as f:
        f.write(image_bytes)

    predicted_class, confidence = predict(filepath, model_name)

    return jsonify({
        "prediction": predicted_class,
        "confidence": float(confidence),
        "image_url": "/static/uploads/" + filename
    })

if __name__ == "__main__":
    app.run(debug=True)