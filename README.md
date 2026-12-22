# Indian Cricket Team Face Identification

Upload a photo -> faces are detected -> each face is matched against trained players -> result shown on the website.
Everything runs on your own computer. No photos are sent anywhere.

## Quick start (Windows)
1. Right-click the ZIP -> **Extract All**.
2. Install Python 3.10-3.12 from python.org if you don't have it (**tick "Add python.exe to PATH"**).
3. Double-click **START_HERE.bat** (first time: installs everything, needs internet; takes a few minutes).
   Next times, double-click **run.bat**.
4. Your browser opens the website. Keep the black window open while using it.

## IMPORTANT: you must add photos first
This ZIP contains **no player photos** (no legally redistributable cricketer dataset could be bundled).
1. Open **Admin** in the website.
2. Type a player name (e.g. *Virat Kohli*), pick 15+ clear photos of him, press **Upload**. Repeat for at least 2 players.
   (Or copy photos into `dataset/Virat_Kohli/` etc.)
3. Press **Train Model** and wait for 100%.
4. Go to **Identify**, upload or drag an image, press **Identify Face**.

Only use photos you are allowed to use (e.g. Kaggle datasets whose licence permits it).

## Reading results
* Green box = recognised. Orange box = **Unknown Person** (no trained player matched well enough).
* "Similarity" is a cosine score between face embeddings, NOT a probability.

## Troubleshooting
* **Python not found** -> install Python and tick "Add to PATH", rerun.
* **Install failed** -> check internet, rerun setup.bat.
* **Model not trained** -> Admin -> add photos -> Train Model.
* **Pretrained models missing** -> Admin -> Download models (needs internet once).
* **Port busy** -> the app automatically picks the next free port; read the URL in the black window.
* **Too few usable faces** -> each player needs 3+ photos where a face is clearly visible.
* **Clear everything** -> History page -> Clear button.

## Technical notes
Detector: OpenCV YuNet. Embedding: OpenCV SFace (128-d). Classifier: linear SVM (scikit-learn).
Unknown rejection: cosine similarity to the predicted player's training faces must be >= 0.363.
Pretrained weights come from the OpenCV Model Zoo and are downloaded by setup.bat.
