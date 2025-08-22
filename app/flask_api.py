from flask import Flask, request, jsonify
from PIL import Image
import io
from src.captioning import generate_caption
from src.segmentation import segment
from src.utils import resize_max

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}

@app.route("/caption", methods=["POST"])
def caption():
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400
    img_bytes = request.files["image"].read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = resize_max(img, 1024)
    cap = generate_caption(img)
    return jsonify(caption=cap)

@app.route("/segment", methods=["POST"])
def segment_api():
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400
    score = float(request.form.get("score", 0.5))
    img_bytes = request.files["image"].read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = resize_max(img, 1024)
    out = segment(img, score_thresh=score)
    return jsonify(
        classes=out["classes"],
        scores=out["scores"]
        # For brevity, masks/boxes omitted from JSON to keep payload small
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
