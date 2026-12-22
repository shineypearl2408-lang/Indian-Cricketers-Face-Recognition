import os
import socket
import sqlite3
import threading
import uuid
import webbrowser
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from werkzeug.utils import secure_filename

import config
from utils import face_engine, training, prediction

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024 * 20  # batch uploads in Admin
training.ensure_dirs()


# ---------------------------------------------------------------- database
def db():
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT, image TEXT, player TEXT,
            similarity REAL, status TEXT, created TEXT)""")


init_db()


# ---------------------------------------------------------------- helpers
def ext_ok(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in config.ALLOWED_EXT


def status_info():
    meta = training.load_meta()
    return {
        "weights": face_engine.weights_present(),
        "model_ready": training.model_ready() and face_engine.weights_present(),
        "meta": meta,
        "training": training.STATE,
    }


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"File too large (limit {config.MAX_UPLOAD_MB} MB per image)."), 413


@app.errorhandler(500)
def server_error(_):
    return jsonify(error="Unexpected server error. See the terminal window for details."), 500


# ---------------------------------------------------------------- pages
@app.route("/")
def index():
    return render_template("index.html", page="home")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", page="dashboard")


@app.route("/players")
def players():
    meta = training.load_meta() or {}
    trained = meta.get("players", {}) if training.model_ready() else {}
    cards = []
    for p in training.dataset_overview():
        cards.append({**p, "count": len(p["images"]), "trained": p["name"] in trained,
                      "cover": p["images"][0] if p["images"] else None})
    return render_template("players.html", page="players", cards=cards)


@app.route("/model")
def model_info():
    return render_template("model_info.html", page="model", s=status_info())


@app.route("/history")
def history():
    with db() as con:
        rows = con.execute("SELECT * FROM history ORDER BY id DESC LIMIT 200").fetchall()
    return render_template("history.html", page="history", rows=rows)


@app.route("/about")
def about():
    return render_template("about.html", page="about")


@app.route("/admin")
def admin():
    return render_template("admin.html", page="admin", overview=training.dataset_overview(), s=status_info())


# ---------------------------------------------------------------- files
@app.route("/uploads/<path:fn>")
def uploads(fn):
    return send_from_directory(config.UPLOAD_DIR, secure_filename(fn))


@app.route("/dataset-image/<folder>/<fn>")
def dataset_image(folder, fn):
    folder, fn = secure_filename(folder), secure_filename(fn)
    d = os.path.join(config.DATASET_DIR, folder)
    if not os.path.isdir(d):
        abort(404)
    return send_from_directory(d, fn)


# ---------------------------------------------------------------- API
@app.route("/api/status")
def api_status():
    return jsonify(status_info())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(status="error", message="No image was sent."), 400
    if not ext_ok(f.filename):
        return jsonify(status="error", message="Unsupported image format. Use JPG, PNG, BMP or WEBP."), 400
    if not training.model_ready():
        return jsonify(status="no_model", message="Model not trained yet. Open the Admin page and press Train Model."), 409
    raw = f.read()
    img = face_engine.load_image(raw)
    if img is None:
        return jsonify(status="error", message="This image is corrupted or cannot be read."), 400
    try:
        result = prediction.predict_image(img)
    except Exception as exc:
        print("Prediction error:", repr(exc))
        return jsonify(status="error", message=f"Prediction failed: {exc}"), 500

    name = uuid.uuid4().hex + "." + f.filename.rsplit(".", 1)[1].lower()
    with open(os.path.join(config.UPLOAD_DIR, name), "wb") as out:
        out.write(raw)
    top = result["faces"][0] if result["faces"] else None
    with db() as con:
        con.execute("INSERT INTO history(image,player,similarity,status,created) VALUES(?,?,?,?,?)",
                    (name, top["name"] if top else "-", top["similarity"] if top else None,
                     result["status"], datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    result["image_url"] = "/uploads/" + name
    # reference photo of the top match
    if top and top["known"]:
        folder = top["name"].replace(" ", "_")
        d = os.path.join(config.DATASET_DIR, folder)
        if os.path.isdir(d):
            imgs = sorted(x for x in os.listdir(d) if x.lower().endswith(training.IMG_EXT))
            if imgs:
                result["reference_url"] = f"/dataset-image/{folder}/{imgs[0]}"
    return jsonify(result)


@app.route("/api/train", methods=["POST"])
def api_train():
    if not training.start_training():
        return jsonify(ok=False, message="Training is already running."), 409
    return jsonify(ok=True, message="Training started.")


@app.route("/api/train/status")
def api_train_status():
    return jsonify(training.STATE)


@app.route("/api/download-weights", methods=["POST"])
def api_download():
    ok, msg = face_engine.download_weights()
    return jsonify(ok=ok, message=msg), (200 if ok else 502)


@app.route("/api/dataset/upload", methods=["POST"])
def api_dataset_upload():
    player = secure_filename((request.form.get("player") or "").strip().replace(" ", "_"))
    if not player:
        return jsonify(ok=False, message="Choose or type a player name."), 400
    d = os.path.join(config.DATASET_DIR, player)
    os.makedirs(d, exist_ok=True)
    saved = rejected = 0
    for f in request.files.getlist("images"):
        if not f.filename or not ext_ok(f.filename):
            rejected += 1
            continue
        raw = f.read()
        if face_engine.load_image(raw) is None:
            rejected += 1
            continue
        fn = uuid.uuid4().hex[:12] + "." + f.filename.rsplit(".", 1)[1].lower()
        with open(os.path.join(d, fn), "wb") as out:
            out.write(raw)
        saved += 1
    return jsonify(ok=saved > 0, message=f"Added {saved} image(s) to {player.replace('_', ' ')}; rejected {rejected}.")


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    with db() as con:
        con.execute("DELETE FROM history")
    for fn in os.listdir(config.UPLOAD_DIR):
        try:
            os.remove(os.path.join(config.UPLOAD_DIR, fn))
        except OSError:
            pass
    return jsonify(ok=True, message="History and uploaded images cleared.")


# ---------------------------------------------------------------- start
def free_port(start=5000):
    for p in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


if __name__ == "__main__":
    port = free_port()
    if port != 5000:
        print(f"Port 5000 is busy, using {port} instead.")
    url = f"http://127.0.0.1:{port}"
    print(f"\n  Cricket Face ID is running at {url}\n  Close this window to stop the server.\n")
    if not face_engine.weights_present():
        print("  NOTE: pretrained face models not found. Open Admin and press 'Download models' (needs internet).")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
