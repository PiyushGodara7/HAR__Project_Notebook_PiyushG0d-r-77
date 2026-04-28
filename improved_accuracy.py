import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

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

# Advanced Feature Engineering
print("Performing advanced feature engineering...")

# Add statistical features
statistical_features = pd.DataFrame({
    'mean': X.mean(axis=1),
    'std': X.std(axis=1),
    'max': X.max(axis=1),
    'min': X.min(axis=1),
    'range': X.max(axis=1) - X.min(axis=1),
    'median': X.median(axis=1),
    'skew': X.skew(axis=1),
    'kurtosis': X.kurtosis(axis=1),
    'iqr': X.quantile(0.75, axis=1) - X.quantile(0.25, axis=1)
})

# Add rolling window features
window_size = 5
rolling_features = []
for col in X.columns:
    if 'sensor' in col:
        rolling_df = pd.DataFrame({
            f'{col}_rolling_mean': X[col].rolling(window=window_size).mean(),
            f'{col}_rolling_std': X[col].rolling(window=window_size).std(),
            f'{col}_rolling_max': X[col].rolling(window=window_size).max(),
            f'{col}_rolling_min': X[col].rolling(window=window_size).min()
        })
        rolling_features.append(rolling_df)

# Combine all features
X = pd.concat([X, statistical_features] + rolling_features, axis=1)
X = X.fillna(method='bfill').fillna(method='ffill')

# Feature Selection and Scaling
print("Performing feature selection and scaling...")
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA components: {pca.n_components_}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, stratify=y, random_state=42
)

# Define models with optimized hyperparameters
print("Initializing models...")
xgb = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    random_state=42
)

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    bootstrap=True,
    random_state=42
)

lgbm = LGBMClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=5,
    random_state=42
)

gbm = GradientBoostingClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

svm = SVC(
    C=10,
    kernel='rbf',
    gamma='scale',
    probability=True,
    random_state=42
)

# Create voting classifier
print("Creating ensemble model...")
voting_clf = VotingClassifier(
    estimators=[
        ('xgb', xgb),
        ('rf', rf),
        ('lgbm', lgbm),
        ('gbm', gbm),
        ('svm', svm)
    ],
    voting='soft',
    weights=[2, 2, 2, 1, 1]
)

# Train the ensemble model
print("Training ensemble model...")
voting_clf.fit(X_train, y_train)

# Make predictions
y_pred = voting_clf.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\n✅ Ensemble Model Accuracy: {accuracy:.2f}%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Cross-validation scores
print("\nPerforming cross-validation...")
scores = cross_val_score(voting_clf, X_pca, y, cv=5)
print(f"Cross-validation scores: {scores}")
print(f"Mean CV Accuracy: {scores.mean()*100:.2f}%") 