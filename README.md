# Candidate-fit-score
# Predict Candidate Fit Score

## Objective
This project predicts a candidate’s compatibility score (0–100%) with a job description using NLP and Machine Learning.

## Features
- Resume & job text preprocessing
- TF-IDF text vectorization
- Ridge Regression ML model
- Model performance evaluation
- FastAPI prediction API
- Modular & scalable code structure

## Project Structure
candidate-fit-score/
│
├── data/
├── model/
├── results/
└── src/

## How to preprocess
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
## How to Train
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
import joblib

# Load data
candidates = pd.read_csv('candidates.csv') # columns: id, resume_text, skills
jobs = pd.read_csv('jobs.csv')               # columns: job_id, job_description, required_skills
labels = pd.read_csv('labels.csv')           # columns: candidate_id, job_id, fit_score

# Merge all data
df = labels.merge(candidates, left_on="candidate_id", right_on="id") \
           .merge(jobs, on="job_id")

print(df.head())

# Create combined text field for feature extraction
df["candidate_profile"] = df["resume_text"].fillna("") + " " + df["skills"].fillna("")
df["job_profile"] = df["job_description"].fillna("") + " " + df["required_skills"].fillna("")

df["candidate_profile"] = df["candidate_profile"].apply(clean_text)
df["job_profile"] = df["job_profile"].apply(clean_text)

# Combine candidate + job text
df["combined_text"] = df["candidate_profile"] + " [SEP] " + df["job_profile"]

# Vectorization
tfidf = TfidfVectorizer(max_features=7000)
X = tfidf.fit_transform(df["combined_text"])
y = df["fit_score"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)
# Predictions
pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("Model Performance:")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

print("\nModel Evaluation")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Save files

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fit_model.pkl")
joblib.dump(tfidf, "model/tfidf.pkl")

print("Model trained and saved successfully!")
# Save evaluation results
os.makedirs("results", exist_ok=True)
with open("results/evaluation.txt", "w") as f:
    f.write(f"MSE = {mse}\nR2 Score = {r2}\n")

print("\nModel and vectorizer saved successfully!")

## How to Predict
import joblib
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_fit(candidate_text, job_text):
    # Load trained model & vectorizer
    model = joblib.load("model/fit_model.pkl")
    tfidf = joblib.load("model/tfidf.pkl")

    # Clean
    candidate_text = clean_text(candidate_text)
    job_text = clean_text(job_text)

    # Combine
    combined = candidate_text + " [SEP] " + job_text

    # Vectorize
    X = tfidf.transform([combined])

    # Predict
    score = model.predict(X)[0]
    score = min(max(score, 0), 100)   # clip between 0–100%

    return round(score, 2)


# Example
candidate = "Experienced Python developer skilled in ML, scikit-learn, NLP, Pandas, NumPy."
job = "Looking for ML Intern with Python, Data Science, NLP knowledge."

print("Candidate Fit Score:", predict_fit(candidate, job))
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("model/fit_model.pkl")
tfidf = joblib.load("model/tfidf.pkl")

class Input(BaseModel):
    candidate: str
    job: str

@app.post("/predict")
def predict(data: Input):
    c = clean_text(data.candidate)
    j = clean_text(data.job)
    X = tfidf.transform([c + " [SEP] " + j])
    score = model.predict(X)[0]
    score = min(max(score, 0), 100)
    return {"fit_score": round(score, 2)}

## Run API Server
