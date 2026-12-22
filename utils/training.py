"""Dataset scan, feature extraction, SVM training, evaluation, model saving."""
import json
import os
import threading
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

import config
from utils import face_engine

IMG_EXT = tuple("." + e for e in config.ALLOWED_EXT)
STATE = {"running": False, "progress": 0, "message": "Idle", "ok": None, "log": []}
_lock = threading.Lock()


def _set(**kw):
    with _lock:
        STATE.update(kw)


def _log(msg):
    print(msg)
    with _lock:
        STATE["log"] = (STATE["log"] + [msg])[-40:]
        STATE["message"] = msg


def ensure_dirs():
    for d in (config.DATASET_DIR, config.MODELS_DIR, config.PRETRAINED_DIR, config.UPLOAD_DIR,
              os.path.dirname(config.DB_PATH)):
        os.makedirs(d, exist_ok=True)
    for p in config.PLAYERS:
        os.makedirs(os.path.join(config.DATASET_DIR, p), exist_ok=True)


def dataset_overview():
    """[{folder, name, images:[filenames]}] for every player folder found."""
    ensure_dirs()
    out = []
    for folder in sorted(os.listdir(config.DATASET_DIR)):
        full = os.path.join(config.DATASET_DIR, folder)
        if not os.path.isdir(full):
            continue
        imgs = sorted(f for f in os.listdir(full) if f.lower().endswith(IMG_EXT))
        out.append({"folder": folder, "name": folder.replace("_", " "), "images": imgs})
    return out


def load_meta():
    try:
        with open(config.META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def model_ready():
    return os.path.isfile(config.CLASSIFIER_PATH) and load_meta() is not None


def _train_worker():
    t0 = time.time()
    try:
        _set(running=True, progress=2, ok=None, log=[])
        _log("Checking pretrained face models ...")
        if not face_engine.weights_present():
            ok, msg = face_engine.download_weights(_log)
            if not ok:
                _set(running=False, ok=False, progress=0, message=msg)
                return
        engine = face_engine.FaceEngine()
        overview = [p for p in dataset_overview() if p["images"]]
        if len(overview) < config.MIN_PLAYERS:
            _set(running=False, ok=False, progress=0,
                 message=f"Dataset has {len(overview)} player folder(s) with images; at least {config.MIN_PLAYERS} are needed. "
                         "Add photos in the Admin page (or drop them into dataset/<Player_Name>/).")
            return

        X, y, skipped = [], [], []
        total = sum(len(p["images"]) for p in overview)
        done = 0
        for p in overview:
            for fn in p["images"]:
                done += 1
                _set(progress=5 + int(70 * done / total))
                path = os.path.join(config.DATASET_DIR, p["folder"], fn)
                img = face_engine.load_image(path)
                if img is None:
                    skipped.append(f"{p['folder']}/{fn}: unreadable image")
                    continue
                faces = engine.detect(img)
                if not faces:
                    skipped.append(f"{p['folder']}/{fn}: no face found")
                    continue
                face = faces[0]  # largest face
                X.append(engine.embed(img, face)); y.append(p["name"])
                try:
                    X.append(engine.embed_flipped(img, face)); y.append(p["name"])
                except Exception:
                    pass
            _log(f"Processed {p['name']}")

        X, y = np.array(X), np.array(y)
        counts = {n: int((y == n).sum() // 2) for n in sorted(set(y))}
        usable = [n for n, c in counts.items() if c >= config.MIN_FACES_PER_PLAYER]
        dropped = [n for n in counts if n not in usable]
        if len(usable) < config.MIN_PLAYERS:
            _set(running=False, ok=False, progress=0,
                 message=f"Too few usable faces. Each player needs at least {config.MIN_FACES_PER_PLAYER} photos with a "
                         f"clearly detectable face (usable counts: {counts}).")
            return
        mask = np.isin(y, usable)
        X, y = X[mask], y[mask]

        _log("Training SVM classifier ...")
        _set(progress=80)
        metrics = None
        min_count = min(int((y == n).sum()) for n in usable)
        if min_count >= 8:  # >=4 photos per player (x2 with flips) -> hold out 20% for evaluation
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            ev = SVC(kernel="linear", C=1.0).fit(Xtr, ytr)
            pred = ev.predict(Xte)
            metrics = {
                "accuracy": round(float(accuracy_score(yte, pred)), 4),
                "test_samples": int(len(yte)),
                "per_class": classification_report(yte, pred, output_dict=True, zero_division=0),
                "note": "Hold-out 20%. Flipped copies of a photo may land in both splits, so this can be optimistic.",
            }
        clf = SVC(kernel="linear", C=1.0).fit(X, y)

        joblib.dump({"clf": clf, "X": X, "y": y}, config.CLASSIFIER_PATH)
        meta = {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "players": {n: counts[n] for n in usable},
            "dropped_players": dropped,
            "total_images": int(total),
            "faces_used": int(len(y) // 2),
            "skipped": skipped[:50],
            "skipped_count": len(skipped),
            "metrics": metrics,
            "train_seconds": round(time.time() - t0, 1),
            "threshold": config.SIMILARITY_THRESHOLD,
        }
        with open(config.META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        msg = f"Training complete: {len(usable)} players, {meta['faces_used']} faces."
        if dropped:
            msg += f" Skipped (too few usable photos): {', '.join(dropped)}."
        _set(running=False, ok=True, progress=100)
        _log(msg)
    except Exception as exc:
        _set(running=False, ok=False, progress=0, message=f"Training failed: {exc}")
        print("Training error:", repr(exc))


def start_training():
    with _lock:
        if STATE["running"]:
            return False
        STATE["running"] = True
    threading.Thread(target=_train_worker, daemon=True).start()
    return True


if __name__ == "__main__":  # command-line training (used by train_model.py)
    _train_worker()
    print(STATE["message"])
