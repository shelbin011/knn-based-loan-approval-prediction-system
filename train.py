import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier

def train():
    df = pd.read_csv('loan_approval_dataset.csv')
    df.columns = df.columns.str.strip()
    df = df.drop('loan_id', axis=1)
    
    le_edu = LabelEncoder()
    le_emp = LabelEncoder()
    le_status = LabelEncoder()
    
    df['education'] = le_edu.fit_transform(df['education'].str.strip())
    df['self_employed'] = le_emp.fit_transform(df['self_employed'].str.strip())
    df['loan_status'] = le_status.fit_transform(df['loan_status'].str.strip())
    
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, y_train)
    
    pickle.dump(knn_model, open("loan_knn_model.pkl", "wb"))
    pickle.dump(scaler, open("scaler.pkl", "wb"))
    
    # Also save the feature names just in case
    with open("feature_names.pkl", "wb") as f:
        pickle.dump(X.columns.tolist(), f)
        
    print("Training complete. Models saved.")

if __name__ == "__main__":
    train()
