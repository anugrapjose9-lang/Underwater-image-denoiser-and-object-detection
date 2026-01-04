from flask import Flask, render_template, request, send_file
from ultralytics import YOLO
import cv2
import os
from PIL import Image
import numpy as np

app = Flask(__name__)

model = YOLO("yolov8n.pt")

UPLOAD_FOLDER = "static/outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["image"]

    input_path = os.path.join(UPLOAD_FOLDER, "input.jpg")
    file.save(input_path)

    image = cv2.imread(input_path)

    denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    denoise_path = os.path.join(UPLOAD_FOLDER, "denoised.jpg")
    cv2.imwrite(denoise_path, denoised)

    results = model.predict(denoise_path, save=True, project=UPLOAD_FOLDER, name="det", exist_ok=True)

    result_dir = str(results[0].save_dir)
    result_img = os.path.join(result_dir, "denoised.jpg")

    return send_file(result_img, mimetype="image/jpg")

if __name__ == "__main__":
    app.run(debug=True)
