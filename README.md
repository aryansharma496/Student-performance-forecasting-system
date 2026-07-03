# Student Performance Prediction System

A simple Streamlit app that predicts student final marks using a Random Forest Regressor.

## Project Structure

- app.py: Streamlit web interface
- train_model.py: Trains and saves the machine learning model
- student_performance.csv: Dataset used for training
- student_performance_model.pkl: Trained model file
- requirements.txt: Python dependencies

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python train_model.py
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Features

- Predicts final exam marks
- Uses Random Forest Regressor
- Interactive Streamlit UI
- Performance category feedback
