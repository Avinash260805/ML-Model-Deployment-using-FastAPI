📌 Overview

This project demonstrates an end-to-end Machine Learning system where a trained ML model is deployed as a RESTful API using FastAPI. The focus is on production-style design, consistent preprocessing, and reliable inference.

⚙️ What this project does

Trains a classification model using Scikit-learn

Applies data preprocessing, categorical encoding, and feature scaling

Saves trained artifacts (model.pkl, scaler.pkl, features.pkl)

Exposes a /predict API endpoint for real-time inference

Validates input data using Pydantic to prevent schema errors

🏗️ Tech Stack

Python

Scikit-learn

FastAPI

Pandas, NumPy

🚀 How to Run
pip install -r requirements.txt
uvicorn app:app --reload


Open in browser:

http://127.0.0.1:8000/docs

🎯 Key Learning

This project highlights ML system design fundamentals, including separation of training and serving, input validation, and consistent preprocessing for production-ready inference.
