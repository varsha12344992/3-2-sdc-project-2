"""
Model training module
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import joblib
import config
from preprocess import Preprocessor
from data_loader import DataLoader

class ModelTrainer:
    def __init__(self):
        self.model = None
        self.best_params = None
        
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest classifier"""
        rf_params = {
            'n_estimators': [100, 200],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5, 10]
        }
        
        rf = RandomForestClassifier(random_state=config.RANDOM_STATE)
        grid_search = GridSearchCV(
            rf, rf_params, 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print("Random Forest Training Complete!")
        print(f"Best Parameters: {self.best_params}")
        print(f"Best CV Score: {grid_search.best_score_:.4f}")
        
        return self.model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost classifier"""
        xgb_params = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'n_estimators': [100, 200],
            'subsample': [0.8, 1.0]
        }
        
        xgb = XGBClassifier(random_state=config.RANDOM_STATE)
        grid_search = GridSearchCV(
            xgb, xgb_params,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print("XGBoost Training Complete!")
        print(f"Best Parameters: {self.best_params}")
        print(f"Best CV Score: {grid_search.best_score_:.4f}")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the trained model"""
        if self.model is None:
            print("Error: No model trained yet.")
            return None
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        print(f"Test Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("="*50)
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'report': classification_report(y_test, y_pred, output_dict=True)
        }
    
    def save_model(self, path=config.MODEL_PATH):
        """Save the trained model"""
        if self.model is not None:
            joblib.dump(self.model, path)
            print(f"Model saved to {path}")
        else:
            print("Error: No model to save.")
    
    def load_model(self, path=config.MODEL_PATH):
        """Load a saved model"""
        self.model = joblib.load(path)
        print(f"Model loaded from {path}")
        return self.model

def train_pipeline():
    """Complete training pipeline"""
    print("Starting Diabetes Prediction Training Pipeline...")
    print("="*60)
    
    # Step 1: Load data
    print("Step 1: Loading data...")
    loader = DataLoader()
    data = loader.load_data()
    if data is None:
        return
    
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Step 2: Preprocess data
    print("\nStep 2: Preprocessing data...")
    preprocessor = Preprocessor()
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Step 3: Handle class imbalance
    print("\nStep 3: Handling class imbalance...")
    X_resampled, y_resampled = preprocessor.handle_imbalance(X_train_scaled, y_train)
    
    # Step 4: Train model
    print("\nStep 4: Training model...")
    trainer = ModelTrainer()
    
    # Choose one model to train
    print("\nChoose model to train:")
    print("1. Random Forest")
    print("2. XGBoost")
    choice = input("Enter your choice (1 or 2): ")
    
    if choice == '1':
        model = trainer.train_random_forest(X_resampled, y_resampled)
    else:
        model = trainer.train_xgboost(X_resampled, y_resampled)
    
    # Step 5: Evaluate model
    print("\nStep 5: Evaluating model...")
    results = trainer.evaluate_model(X_test_scaled, y_test)
    
    # Step 6: Save model and scaler
    print("\nStep 6: Saving artifacts...")
    trainer.save_model()
    preprocessor.save_scaler()
    
    print("\nTraining pipeline completed successfully!")
    return trainer, preprocessor, results

if __name__ == "__main__":
    train_pipeline()