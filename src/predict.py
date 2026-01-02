"""
Prediction module
"""
import pandas as pd
import numpy as np
import joblib
import config
from preprocess import Preprocessor

class DiabetesPredictor:
    def __init__(self, model_path=config.MODEL_PATH, scaler_path=config.SCALER_PATH):
        self.model = None
        self.scaler = None
        self.load_model(model_path)
        self.load_scaler(scaler_path)
        
    def load_model(self, path):
        """Load trained model"""
        try:
            self.model = joblib.load(path)
            print(f"Model loaded successfully from {path}")
        except FileNotFoundError:
            print(f"Error: Model file not found at {path}")
            self.model = None
    
    def load_scaler(self, path):
        """Load scaler"""
        try:
            self.scaler = joblib.load(path)
            print(f"Scaler loaded successfully from {path}")
        except FileNotFoundError:
            print(f"Error: Scaler file not found at {path}")
            self.scaler = None
    
    def predict_single(self, features):
        """
        Predict diabetes for a single sample
        
        Parameters:
        features (dict): Dictionary containing feature values
        Expected keys: Pregnancies, Glucose, BloodPressure, SkinThickness,
                      Insulin, BMI, DiabetesPedigreeFunction, Age
        """
        if self.model is None or self.scaler is None:
            print("Error: Model or scaler not loaded")
            return None
        
        # Create DataFrame from input features
        input_df = pd.DataFrame([features])
        
        # Ensure all required features are present
        for feature in config.FEATURES:
            if feature not in input_df.columns:
                print(f"Error: Missing feature {feature}")
                return None
        
        # Reorder columns to match training data
        input_df = input_df[config.FEATURES]
        
        # Handle zeros in medical features
        medical_features = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        input_df[medical_features] = input_df[medical_features].replace(0, np.nan)
        
        # Fill NaN values with median (you should use the same median from training)
        # For simplicity, we'll use typical medians
        typical_medians = {
            'Glucose': 120,
            'BloodPressure': 72,
            'SkinThickness': 29,
            'Insulin': 125,
            'BMI': 32.0
        }
        
        for col in medical_features:
            if col in input_df.columns and input_df[col].isna().any():
                input_df[col] = input_df[col].fillna(typical_medians.get(col, input_df[col].median()))
        
        # Scale features
        input_scaled = self.scaler.transform(input_df)
        
        # Make prediction
        prediction = self.model.predict(input_scaled)
        probability = self.model.predict_proba(input_scaled)
        
        result = {
            'prediction': int(prediction[0]),
            'probability': float(probability[0][1]),  # Probability of diabetes
            'interpretation': 'Diabetic' if prediction[0] == 1 else 'Non-Diabetic'
        }
        
        return result
    
    def predict_batch(self, features_list):
        """
        Predict diabetes for multiple samples
        
        Parameters:
        features_list (list): List of dictionaries containing feature values
        """
        if self.model is None or self.scaler is None:
            print("Error: Model or scaler not loaded")
            return None
        
        results = []
        for features in features_list:
            result = self.predict_single(features)
            if result:
                results.append(result)
        
        return results
    
    def get_feature_importance(self):
        """Get feature importance from the model"""
        if self.model is None:
            print("Error: Model not loaded")
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': config.FEATURES,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            print("Model does not support feature importance")
            return None

def predict_example():
    """Example usage of the predictor"""
    predictor = DiabetesPredictor()
    
    # Example patient data
    example_patient = {
        'Pregnancies': 6,
        'Glucose': 148,
        'BloodPressure': 72,
        'SkinThickness': 35,
        'Insulin': 0,
        'BMI': 33.6,
        'DiabetesPedigreeFunction': 0.627,
        'Age': 50
    }
    
    result = predictor.predict_single(example_patient)
    
    if result:
        print("\n" + "="*50)
        print("DIABETES PREDICTION RESULT")
        print("="*50)
        print(f"Prediction: {result['interpretation']}")
        print(f"Confidence: {result['probability']:.2%}")
        print("="*50)
    
    # Show feature importance
    importance_df = predictor.get_feature_importance()
    if importance_df is not None:
        print("\nFeature Importance:")
        print(importance_df.to_string())

if __name__ == "__main__":
    predict_example()