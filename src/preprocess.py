"""
Data preprocessing module
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import config

class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def scale_features(self, X_train, X_test):
        """Scale features using StandardScaler"""
        # Fit scaler on training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame with column names
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
        
        return X_train_scaled, X_test_scaled
    
    def handle_imbalance(self, X_train, y_train):
        """Handle class imbalance using SMOTE"""
        smote = SMOTE(random_state=config.RANDOM_STATE)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
        print(f"Original training shape: {X_train.shape}")
        print(f"Resampled training shape: {X_resampled.shape}")
        print(f"Original class distribution: {y_train.value_counts().to_dict()}")
        print(f"Resampled class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        return X_resampled, y_resampled
    
    def detect_outliers(self, X):
        """Detect outliers using IQR method"""
        Q1 = X.quantile(0.25)
        Q3 = X.quantile(0.75)
        IQR = Q3 - Q1
        
        outliers = ((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR)))
        outlier_counts = outliers.sum()
        
        print("Outlier detection summary:")
        for col in outlier_counts.index:
            print(f"{col}: {outlier_counts[col]} potential outliers")
        
        return outliers
    
    def save_scaler(self, path=config.SCALER_PATH):
        """Save the fitted scaler"""
        joblib.dump(self.scaler, path)
        print(f"Scaler saved to {path}")
    
    def load_scaler(self, path=config.SCALER_PATH):
        """Load a saved scaler"""
        self.scaler = joblib.load(path)
        print(f"Scaler loaded from {path}")
        return self.scaler