# 🏡 Trend-Aware House Price Prediction

A machine learning–based **Streamlit web application** that predicts house prices using historical housing data. The project also includes **SHAP-based explainability** to understand how different features influence the predicted price.

---

## 📌 Project Overview

House price prediction is a common and important problem in real estate analytics.  
This project builds an end-to-end **machine learning pipeline** that:

- Trains a regression model on housing data
- Saves the trained model for reuse
- Predicts house prices through a Streamlit web interface
- Explains model predictions using **SHAP (Explainable AI)**

The focus is on building a **clear, interpretable, and deployable ML project**, suitable for academic, internship, and portfolio use.

---

## 🚀 Features

- 📊 House price prediction using machine learning
- 🌐 Interactive **Streamlit web application**
- 🧠 Model training and persistence
- 🔍 SHAP-based model explainability
- 📁 Clean and modular project structure
- 💼 Resume and internship friendly implementation

---

## 🛠️ Tech Stack

- **Language:** Python  
- **Web Framework:** Streamlit  
- **Machine Learning:** scikit-learn  
- **Explainability:** SHAP  
- **Data Handling:** pandas, numpy  
- **Model Storage:** Pickle  

---

## 📂 Project Structure

Trend_Aware_House_Price_Prediction/
│
├── app.py # Streamlit web application
├── train_model.py # Model training script
├── requirements.txt # Project dependencies
├── run_app.bat # Windows script to run the app
│
├── data/
│ └── housing.csv # Dataset used for training
│
├── models/
│ └── model.pkl # Trained ML model
│
├── explainability/
│ └── shap_analysis.py # SHAP-based explainability
│
└── README.md # Project documentation
