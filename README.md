# Aerial Object Classification & Detection

An AI-powered web application for aerial image classification and object detection using Deep Learning.

## 🚀 Live Demo

**[👉 Click Here to Open the Live Application](https://aerial-object-classification-detection-efk73jxd9c97dhqyzdubxy.streamlit.app/Image_Classification)**

Try the deployed application directly without installing anything.

## 📌 Project Overview

This project focuses on identifying aerial objects and detecting objects in images using deep learning models. It provides an interactive interface built with Streamlit.

## ✨ Features

- **Image Classification:** Classify aerial images into Bird and Drone categories.
- **Multiple Classification Models:** Compare Custom CNN, ResNet50, MobileNetV2 and EfficientNetB0.
- **Object Detection:** Detect objects in aerial images using a trained YOLO model.
- **Model Comparison:** Evaluate classification model performance.
- **Interactive Dashboard:** Use the application through a Streamlit interface.

## 🧠 Technologies Used

- Python
- TensorFlow / Keras
- YOLO
- Streamlit
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-learn

## 📂 Project Structure

```text
Aerial Object Classification & Detection/
│
├── app/
│   ├── app.py
│   ├── pages/
│   │   ├── 1_Image_Classification.py
│   │   ├── 2_Object_Detection.py
│   │   └── 3_Results.py
│   ├── utils/
│   │   ├── classification.py
│   │   ├── detection.py
│   │   ├── config.py
│   │   └── ui.py
│   └── requirements.txt
│
├── models/
│   ├── classification/
│   └── detection/
│
├── classification_dataset/
│
├── Object_Detaction_Dataset/
│
└── README.md
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/KartikPrasad05/Aerial-Object-Classification-Detection.git
```

### 2. Navigate to the application folder

```bash
cd Aerial-Object-Classification-Detection/app
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

## 📊 Classification Models

The project includes the following trained models:

- Custom CNN
- ResNet50
- MobileNetV2
- EfficientNetB0

## 🎯 Project Objective

To explore deep learning techniques for aerial image classification and object detection, with an interactive interface for testing and comparing trained models.

## 👨‍💻 Developer

**Kartik Prasad**

GitHub: [KartikPrasad05](https://github.com/KartikPrasad05)

## 🌐 Live Application

[Open Aerial Object Classification & Detection](https://aerial-object-classification-detection-efk73jxd9c97dhqyzdubxy.streamlit.app/Image_Classification)
