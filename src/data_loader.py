"""
Data loading and preparation module
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import config

class DataLoader:
    def __init__(self, data_path=config.DATA_PATH):
        self.data_path = data_path
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self):
        """Load diabetes dataset"""
        try:
            self.data = pd.read_csv(self.data_path)
            print(f"Dataset loaded successfully. Shape: {self.data.shape}")
            print(f"Columns: {self.data.columns.tolist()}")
            return self.data
        except FileNotFoundError:
            print(f"Error: File not found at {self.data_path}")
            return None
            
    def split_data(self):
        """Split data into training and testing sets"""
        if self.data is None:
            print("Error: Data not loaded. Call load_data() first.")
            return None
            
        X = self.data[config.FEATURES]
        y = self.data[config.TARGET]
        
        # Handle zeros in medical features (likely missing data)
        # Replace zeros with NaN for features where zero is not valid
        medical_features = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        X[medical_features] = X[medical_features].replace(0, np.nan)
        
        # Fill NaN values with median
        X = X.fillna(X.median())
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=config.TEST_SIZE, 
            random_state=config.RANDOM_STATE,
            stratify=y
        )
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Testing set: {self.X_test.shape}")
        print(f"Class distribution in training: {self.y_train.value_counts().to_dict()}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_class_distribution(self):
        """Get class distribution of the target variable"""
        if self.data is not None:
            distribution = self.data[config.TARGET].value_counts()
            print("Class Distribution:")
            print(f"Non-Diabetic (0): {distribution.get(0, 0)} samples")
            print(f"Diabetic (1): {distribution.get(1, 0)} samples")
            return distribution
        return None