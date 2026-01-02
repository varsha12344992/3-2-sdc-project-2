"""
Model evaluation and visualization module
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, 
    classification_report, roc_curve, precision_recall_curve
)
import joblib
import config
from data_loader import DataLoader
from preprocess import Preprocessor

class ModelEvaluator:
    def __init__(self, model_path=config.MODEL_PATH, scaler_path=config.SCALER_PATH):
        self.model = None
        self.scaler = None
        self.results = {}
        
        # Load model and scaler
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
        except FileNotFoundError as e:
            print(f"Error loading files: {e}")
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test data"""
        if self.model is None or self.scaler is None:
            print("Error: Model or scaler not loaded")
            return None
        
        # Scale test data
        X_test_scaled = self.scaler.transform(X_test)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Store results
        self.results = {
            'y_true': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'metrics': metrics,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        # Print metrics
        self.print_metrics()
        
        return self.results
    
    def print_metrics(self):
        """Print evaluation metrics"""
        if not self.results:
            print("No evaluation results available")
            return
        
        metrics = self.results['metrics']
        
        print("\n" + "="*60)
        print("MODEL EVALUATION METRICS")
        print("="*60)
        for metric_name, value in metrics.items():
            print(f"{metric_name.capitalize()}: {value:.4f}")
        print("="*60)
        
        print("\nCLASSIFICATION REPORT:")
        print(classification_report(self.results['y_true'], self.results['y_pred']))
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix"""
        if not self.results:
            print("No evaluation results available")
            return
        
        cm = self.results['confusion_matrix']
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Non-Diabetic', 'Diabetic'],
                    yticklabels=['Non-Diabetic', 'Diabetic'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png')
        plt.show()
    
    def plot_roc_curve(self):
        """Plot ROC curve"""
        if not self.results:
            print("No evaluation results available")
            return
        
        fpr, tpr, thresholds = roc_curve(
            self.results['y_true'], 
            self.results['y_pred_proba']
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {self.results["metrics"]["roc_auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/roc_curve.png')
        plt.show()
    
    def plot_precision_recall_curve(self):
        """Plot Precision-Recall curve"""
        if not self.results:
            print("No evaluation results available")
            return
        
        precision, recall, thresholds = precision_recall_curve(
            self.results['y_true'],
            self.results['y_pred_proba']
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label='Precision-Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/precision_recall_curve.png')
        plt.show()
    
    def plot_feature_importance(self):
        """Plot feature importance"""
        if self.model is None:
            print("Model not loaded")
            return
        
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': config.FEATURES,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x='importance', y='feature', data=feature_importance)
            plt.title('Feature Importance')
            plt.xlabel('Importance')
            plt.ylabel('Features')
            plt.tight_layout()
            plt.savefig('results/feature_importance.png')
            plt.show()
            
            return feature_importance
        else:
            print("Model does not support feature importance")
            return None

def run_evaluation():
    """Run complete evaluation pipeline"""
    print("Starting Evaluation Pipeline...")
    print("="*60)
    
    # Create directories for results
    import os
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Load and prepare data
    loader = DataLoader()
    data = loader.load_data()
    
    if data is None:
        return
    
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Scale features
    preprocessor = Preprocessor()
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    if evaluator.model is None:
        print("Error: Could not load model for evaluation")
        return
    
    # Run evaluation
    results = evaluator.evaluate(X_test, y_test)
    
    if results:
        # Generate visualizations
        print("\nGenerating visualizations...")
        evaluator.plot_confusion_matrix()
        evaluator.plot_roc_curve()
        evaluator.plot_precision_recall_curve()
        feature_importance = evaluator.plot_feature_importance()
        
        # Save evaluation report
        save_evaluation_report(results, feature_importance)
        
        print("\nEvaluation completed successfully!")
        print("Results saved in 'results/' directory")

def save_evaluation_report(results, feature_importance=None):
    """Save evaluation report to CSV"""
    report_df = pd.DataFrame([results['metrics']])
    
    if feature_importance is not None:
        report_df.to_csv('results/evaluation_metrics.csv', index=False)
        feature_importance.to_csv('results/feature_importance.csv', index=False)
    
    print("\nEvaluation Report:")
    print(report_df.to_string())

if __name__ == "__main__":
    run_evaluation()