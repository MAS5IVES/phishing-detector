"""
Baseline model: Kaggle cleaned dataset only, no Tranco legitimate domains.

Run from anywhere:
    python model/train_cleaned_only.py

Exists purely as a comparison point for the production model. Features are
extracted live rather than loaded from data/featurized_dataset.csv, so the
saved model always matches whatever features.py currently produces — which
is what makes the baseline comparison reproducible after a feature revision.
"""

import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.append(HERE)

from features import extract_features

DATA_PATH = os.path.join(ROOT, 'data', 'cleaned_dataset.csv')
MODEL_OUT = os.path.join(HERE, 'phishing_model_cleaned_only.pkl')
NAMES_OUT = os.path.join(HERE, 'feature_names_cleaned_only.pkl')

print("Loading CLEANED dataset (no Tranco)...")
df = pd.read_csv(DATA_PATH)


def encode_label(label):
    if label == 'phishing':
        return 1
    elif label == 'malware':
        return 1
    else:                     # benign + defacement = safe
        return 0


df['label'] = df['type'].apply(encode_label)

print(f"Extracting features for {len(df):,} URLs (several minutes)...")
X = pd.DataFrame([extract_features(str(u)) for u in df['url']])
y = df['label']
print(f"  {X.shape[1]} features produced.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Random Forest (cleaned-only)...")
model = RandomForestClassifier(
    n_estimators=100, max_depth=30, min_samples_split=5,
    random_state=42, n_jobs=-1, class_weight='balanced'
)
model.fit(X_train, y_train)

joblib.dump(model, MODEL_OUT)
joblib.dump(list(X.columns), NAMES_OUT)
print(f"Saved: {os.path.basename(MODEL_OUT)} ({X.shape[1]} features)")
print("Now run: python model/evaluate.py --n 500")
