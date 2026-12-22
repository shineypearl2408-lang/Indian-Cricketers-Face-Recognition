"""Central configuration. Nothing here needs editing for normal use."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PRETRAINED_DIR = os.path.join(MODELS_DIR, "pretrained")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.path.join(BASE_DIR, "database", "history.db")
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "classifier_compressed.joblib")
META_PATH = os.path.join(MODELS_DIR, "meta.json")

# Suggested players. Folders are created automatically; any extra folder you add
# inside dataset/ is detected automatically too.
PLAYERS = [
    "Virat_Kohli", "Rohit_Sharma", "MS_Dhoni", "Shubman_Gill", "Hardik_Pandya",
    "KL_Rahul", "Ravindra_Jadeja", "Jasprit_Bumrah", "Suryakumar_Yadav", "Rishabh_Pant",
]

ALLOWED_EXT = {"jpg", "jpeg", "png", "bmp", "webp"}
MAX_UPLOAD_MB = 10
MAX_SIDE = 1280            # images larger than this are downscaled before detection

# Pretrained weights from the official OpenCV Model Zoo (Apache-2.0 / MIT licensed).
WEIGHTS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

# SFace's published cosine-similarity decision threshold is 0.363. Faces whose best
# similarity to any trained player is below this are reported as "Unknown Person".
SIMILARITY_THRESHOLD = 0.363
MIN_FACES_PER_PLAYER = 3
MIN_PLAYERS = 2
