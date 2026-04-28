import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load and preprocess the dataset
print("Loading dataset...")
df = pd.read_csv('Synthetic_HAR_Dataset.csv')

# Data cleaning
print("Cleaning data...")
df.dropna(inplace=True)

# Label encoding
le = LabelEncoder()
df['Activity'] = le.fit_transform(df['Activity'])

# Split features and target
X = df.drop('Activity', axis=1)
y = df['Activity']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

# Train XGBoost model
print("Training XGBoost model...")
xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
xgb.fit(X_train, y_train)

# Calculate accuracy
accuracy = xgb.score(X_test, y_test) * 100
print(f"\n✅ XGBoost Model Accuracy: {accuracy:.2f}%") 