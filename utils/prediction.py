"""Run the full pipeline on one image: detect -> crop/align -> embed -> SVM -> similarity check."""
import joblib
import numpy as np

import config
from utils import face_engine

_cache = {"mtime": None, "model": None, "engine": None}


def _load():
    import os
    if not os.path.isfile(config.CLASSIFIER_PATH):
        raise FileNotFoundError("Model not trained yet.")
    m = os.path.getmtime(config.CLASSIFIER_PATH)
    if _cache["mtime"] != m:
        _cache["model"] = joblib.load(config.CLASSIFIER_PATH)
        _cache["mtime"] = m
    if _cache["engine"] is None:
        _cache["engine"] = face_engine.FaceEngine()
    return _cache["model"], _cache["engine"]


def predict_image(img):
    """Returns dict with status and per-face results (boxes as fractions of image size)."""
    model, engine = _load()
    h, w = img.shape[:2]
    faces = engine.detect(img)
    if not faces:
        return {"status": "no_face", "faces": [], "message": "No face detected in this image."}
    clf, X, y = model["clf"], model["X"], model["y"]
    out = []
    for f in faces:
        emb = engine.embed(img, f)
        label = clf.predict([emb])[0]
        sims = X @ emb  # cosine similarity (all vectors are unit length)
        best_same = float(sims[y == label].max())
        known = best_same >= config.SIMILARITY_THRESHOLD
        out.append({
            "name": str(label) if known else "Unknown Person",
            "closest": str(label),
            "similarity": round(best_same, 3),
            "known": bool(known),
            "box": [float(f[0]) / w, float(f[1]) / h, float(f[2]) / w, float(f[3]) / h],
            "detector_score": round(float(f[-1]), 3),
        })
    known_n = sum(1 for r in out if r["known"])
    if len(out) > 1:
        msg = f"{len(out)} faces detected; {known_n} recognised."
        status = "multiple"
    elif out[0]["known"]:
        msg, status = "Prediction completed successfully.", "ok"
    else:
        msg, status = "Face found but it does not match any trained player: Unknown Person.", "unknown"
    return {"status": status, "faces": out, "message": msg}
