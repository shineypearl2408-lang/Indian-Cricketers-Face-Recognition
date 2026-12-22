# Indian Cricket Team Face Recognition System

### AI-Based Cricket Player Identification Using Python, Computer Vision and Machine Learning

**Live Website:** [Open Cricket Vision](https://indian-cricketers-face-recognition-d9oiicbeu9pth3u8w7px2v.streamlit.app/)

## Project Overview

The Indian Cricket Team Face Recognition System is an AI-based web application designed to identify Indian cricket players from uploaded photographs.

The system uses computer vision and machine learning techniques to detect human faces, extract facial features and compare them against a trained database of cricket players.

Using OpenCV's YuNet face detector, SFace face recognition model and a trained machine learning classifier, the application identifies known players and displays the corresponding names with similarity scores.

The system also identifies unknown individuals when their facial features do not sufficiently match any trained player.

## Objectives

- Develop an AI-based system to identify Indian cricket players.
- Detect multiple faces from uploaded cricket photographs.
- Extract facial features using deep learning-based face recognition.
- Train a machine learning model using cricket player images.
- Match detected faces against trained player data.
- Identify unknown individuals when no reliable match is found.
- Provide an interactive web interface for face identification.

## Key Features

1. **Image Upload** – Upload cricket photographs in JPG, JPEG, PNG, BMP and WEBP formats.
2. **Face Detection** – Detect multiple faces in a single photograph using OpenCV YuNet.
3. **Face Recognition** – Extract facial embeddings using the SFace recognition model.
4. **Player Identification** – Match detected faces against trained Indian cricket players.
5. **Unknown Face Detection** – Identify individuals who do not meet the required similarity threshold.
6. **Similarity Score** – Display the matching score for each detected face.
7. **Visual Results** – Highlight detected faces with bounding boxes and predicted player names.
8. **Model Training** – Train the recognition system using player-specific image datasets.
9. **Interactive Dashboard** – Provide a user-friendly interface through Streamlit.
10. **Result Management** – View recognition results and clear previous results.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Web application interface |
| OpenCV | Image processing and face detection |
| YuNet | Face detection |
| SFace | Facial feature extraction and recognition |
| NumPy | Numerical operations and image processing |
| Scikit-learn | Machine learning classification |
| Joblib | Model serialization and loading |
| HTML | Frontend structure |
| CSS | Website styling |
| JavaScript | Frontend interactions |
| Flask | Web application backend for the redesigned interface |

## Methodology

The application follows these steps:

1. Upload a cricket photograph.
2. Read and preprocess the uploaded image.
3. Detect faces using the YuNet face detection model.
4. Extract facial embeddings using the SFace recognition model.
5. Compare extracted facial features with trained player data.
6. Apply the trained machine learning classifier.
7. Calculate similarity scores for the detected faces.
8. Compare the similarity scores against the defined threshold.
9. Identify known players or classify unmatched faces as unknown.
10. Display the annotated image with predicted names and similarity scores.

### Face Recognition Threshold

The system uses a cosine similarity threshold of **0.363** for unknown-face rejection.

- Similarity score ≥ 0.363: The face can be accepted as a trained player match, subject to the classifier prediction.
- Similarity score < 0.363: The face is classified as an Unknown Person.

The similarity score represents a model matching score, not a probability of identification accuracy.

## Project Structure

```text
Indian-Cricketers-Face-Recognition/
│
├── app.py
├── streamlit_app.py
├── train_model.py
├── config.py
├── requirements.txt
├── README.md
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── main.js
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── players.html
│   ├── history.html
│   ├── admin.html
│   ├── about.html
│   └── model_info.html
│
├── dataset/
│   └── Player_Name/
│       └── player_images
│
├── models/
│   └── trained_model_files
│
└── utils/
    └── face recognition and prediction modules
```

## Deployment

The application is deployed using **Streamlit Community Cloud**, with its source code maintained on GitHub.

**Live Application:** [Try Cricket Vision](https://indian-cricketers-face-recognition-d9oiicbeu9pth3u8w7px2v.streamlit.app/)

**Source Code:** [View GitHub Repository](https://github.com/shineypearl2408-lang/Indian-Cricketers-Face-Recognition)

## Future Enhancements

- Expand the dataset with more Indian and international cricket players.
- Improve face recognition accuracy under different lighting conditions.
- Support real-time face recognition through live video.
- Implement advanced facial feature extraction techniques.
- Add player profile information and career statistics.
- Improve recognition performance for group photographs.
- Develop a more detailed analytics dashboard.
- Enhance model performance with larger and more diverse datasets.

## Project Information

**Project Title:** Indian Cricket Team Face Recognition System

**Domain:** Artificial Intelligence, Computer Vision and Machine Learning

**Development Tools:** Python, VS Code and Streamlit

**Face Detection:** OpenCV YuNet

**Face Recognition:** OpenCV SFace

**Machine Learning:** Scikit-learn

**Deployment Platform:** Streamlit Community Cloud

**Repository:** GitHub
