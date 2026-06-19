# Privacy-Preserving Medical Image Classification using Federated Learning

# Overview

This project implements a privacy-preserving Federated Learning framework for chest X-ray image classification. Multiple hospital clients collaboratively train a CNN model without sharing raw patient data. Model updates are aggregated using Federated Averaging (FedAvg), enabling distributed learning while preserving data privacy.

# Problem Statement

Healthcare organizations possess valuable medical datasets but are often restricted from sharing patient records due to privacy regulations. Traditional centralized machine learning requires aggregating data into a single location, creating privacy and security concerns.

This project addresses the problem by implementing Federated Learning, where hospitals train local models on private data and only share model updates with a central server.

# Architecture

Hospital Clients → Local CNN Training → Privacy Layer → WebSocket Communication → FedAvg Aggregation → Global Model → Streamlit Deployment

# Features

- CNN-based Chest X-Ray Classification
- Federated Learning with Multiple Hospital Clients
- Multi-Round Federated Training
- Federated Averaging (FedAvg)
- Weighted FedAvg
- Privacy-Preserving Noise Injection
- WebSocket-Based Communication
- Streamlit Deployment Interface

# Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- WebSockets
- Federated Learning
- Differential Privacy Concepts

# Dataset

Chest X-Ray Pneumonia Dataset

Classes:

- NORMAL
- PNEUMONIA

# Experimental Results

Baseline CNN:

- Test Accuracy: 76.60%
- Test Loss: 1.7960

Federated Model:

- Test Accuracy: 77.08%
- Test Loss: 1.2412

Communication Rounds:

- 3 Federated Rounds

Hospitals:

- Hospital A
- Hospital B
- Hospital C

# Project Workflow

1. Train baseline CNN.
2. Split dataset into simulated hospitals.
3. Train local hospital models.
4. Aggregate updates using FedAvg.
5. Perform multiple communication rounds.
6. Apply privacy-preserving noise.
7. Evaluate global model.
8. Deploy with Streamlit.

# Future Improvements

- DP-SGD with privacy accounting
- Secure Aggregation
- Non-IID data partitioning
- ResNet/EfficientNet backbones
- Cloud deployment
- Real-time distributed training

# How to Run

Train Baseline Model

python train_cnn.py

Run Federated Training

python federated_round.py

Evaluate Global Model

python -m server.evaluator

Launch Streamlit Demo

python -m streamlit run demo/app.py
