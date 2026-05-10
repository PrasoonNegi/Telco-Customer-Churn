import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv(r"C:\Users\negip\OneDrive\Desktop\Telco-Customer-Churn.csv.csv")

# Drop unwanted columns
columns_to_drop = [
    'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents',
    'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies'
]
df.drop(columns=columns_to_drop, inplace=True, errors='ignore')

# Clean TotalCharges column
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)

# Target distribution
print(df['Churn'].value_counts())
sns.countplot(x='Churn', data=df)
plt.show()

# Split features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Handle imbalance with SMOTE
smote = SMOTE(random_state=42)
x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

# Random Forest model
rf = RandomForestClassifier(random_state=42)
rf.fit(x_train_smote, y_train_smote)
y_pred_rf = rf.predict(x_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# SVM model
svm = SVC(random_state=42)
svm.fit(x_train_smote, y_train_smote)
y_pred_svm = svm.predict(x_test)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))

# Save models
with open("rf_model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("svm_model.pkl", "wb") as f:
    pickle.dump(svm, f)
