# 🚨 Real-Time Streaming Fraud Detection Pipeline

An end-to-end MLOps pipeline designed for low-latency anomaly detection on highly imbalanced financial transaction streams. 

## 🏗️ Architecture Overview

This project simulates a production-grade streaming environment:
1. **Transaction Producer:** A Python script generates simulated credit card transactions (with a ~2% fraud rate) and streams them to Apache Kafka.
2. **Stream Processing (Consumer):** A Kafka consumer ingests the data, performs **real-time feature engineering** (e.g., calculating a rolling 10-minute transaction count per user), and sends the features to a pre-trained XGBoost model.
3. **Model Inference:** The model outputs a fraud probability in real-time, flagging suspicious activity.
4. **MLOps Tracking:** MLflow tracks all offline training experiments, hyperparameters, and model artifacts.

## 🛠️ Tech Stack
- **Streaming:** Apache Kafka, Zookeeper (via Docker)
- **Machine Learning:** Scikit-learn, XGBoost, Imbalanced-learn (SMOTE)
- **MLOps:** MLflow
- **Containerization:** Docker Compose
- **Language:** Python

## 📊 Model Performance
- **Algorithm:** XGBoost Classifier
- **Class Imbalance:** Addressed via SMOTE
- **AUC-ROC Score:** 0.8825
- **Recall:** 75.47% (Optimized to catch fraud, prioritizing low false negatives)
- **Precision:** 15.25%
- **Real-Time Latency:** ~5ms
- **Throughput:** ~9 transactions/second

## 🚀 How to Run Locally

### 1. Start the Infrastructure
Ensure Docker Desktop is running. Spin up Kafka, Zookeeper, and MLflow:
```bash
docker-compose up -d