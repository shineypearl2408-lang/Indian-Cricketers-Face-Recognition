"""Face detection (YuNet) + face embedding (SFace), both run locally via OpenCV."""
import os
import sys
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

DET = os.path.join(config.PRETRAINED_DIR, "face_detection_yunet_2023mar.onnx")
REC = os.path.join(config.PRETRAINED_DIR, "face_recognition_sface_2021dec.onnx")


def weights_present():
    return all(os.path.isfile(p) and os.path.getsize(p) > 100_000 for p in (DET, REC))


def download_weights(log=print):
    """Download the two pretrained model files. Returns (ok, message)."""
    os.makedirs(config.PRETRAINED_DIR, exist_ok=True)
    for name, url in config.WEIGHTS.items():
        dest = os.path.join(config.PRETRAINED_DIR, name)
        if os.path.isfile(dest) and os.path.getsize(dest) > 100_000:
            continue
        try:
            log(f"Downloading {name} ...")
            tmp = dest + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
        except Exception as exc:  # network down, blocked, etc.
            return False, f"Could not download {name}: {exc}. Check your internet connection and try again."
    return True, "Pretrained face models ready."


def load_image(path_or_bytes):
    """Read an image robustly. Returns BGR uint8 array or None if unreadable."""
    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            data = np.frombuffer(path_or_bytes, np.uint8)
        else:
            data = np.fromfile(path_or_bytes, np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    s = max(h, w)
    if s > config.MAX_SIDE:
        f = config.MAX_SIDE / s
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return img


class FaceEngine:
    def __init__(self):
        if not weights_present():
            raise RuntimeError("Pretrained face models are missing. Run setup.bat or press 'Download models' in Admin.")
        self.detector = cv2.FaceDetectorYN.create(DET, "", (320, 320), 0.8, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(REC, "")

    def detect(self, img):
        """Return list of YuNet rows (x,y,w,h,landmarks...,score), largest first."""
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None:
            return []
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def embed(self, img, face_row):
        """Align + crop the face, extract a 128-d L2-normalised embedding."""
        aligned = self.recognizer.alignCrop(img, face_row)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        n = np.linalg.norm(feat)
        return feat / n if n > 0 else feat

    def embed_flipped(self, img, face_row):
        """Embedding of the mirrored face (cheap data augmentation for training)."""
        flipped = cv2.flip(img, 1)
        row = face_row.copy()
        w = img.shape[1]
        row[0] = w - face_row[0] - face_row[2]
        # swap left/right landmarks (re, le, nose, rmouth, lmouth) after mirroring
        lm = face_row[4:14].reshape(5, 2).copy()
        lm[:, 0] = w - lm[:, 0]
        lm = lm[[1, 0, 2, 4, 3]]
        row[4:14] = lm.flatten()
        return self.embed(flipped, row)


if __name__ == "__main__":
    if "--download" in sys.argv:
        ok, msg = download_weights()
        print(msg)
        sys.exit(0 if ok else 1)
