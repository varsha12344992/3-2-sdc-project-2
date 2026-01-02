"""
Configuration file for diabetes prediction project
"""

# Paths
DATA_PATH = "data/diabetes.csv"
MODEL_PATH = "models/diabetes_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Features and target
FEATURES = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
]
TARGET = 'Outcome'

# Hyperparameters for models
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 5,
    'learning_rate': 0.1,
    'random_state': RANDOM_STATE
}