"""
Main application file for diabetes prediction
"""
import sys
import os

# Add src to path before importing
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_loader import DataLoader
    from preprocess import Preprocessor
    from train import train_pipeline
    from evaluate import run_evaluation
    from predict import DiabetesPredictor
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure you have the required modules in the 'src' directory.")
    sys.exit(1)

def main():
    """Main function to run the diabetes prediction system"""
    print("="*60)
    print("DIABETES PREDICTION SYSTEM")
    print("="*60)
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    while True:
        print("\nPlease select an option:")
        print("1. Load and explore data")
        print("2. Train a new model")
        print("3. Evaluate existing model")
        print("4. Make predictions")
        print("5. Run complete pipeline (Train + Evaluate)")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            explore_data()
        elif choice == '2':
            train_new_model()
        elif choice == '3':
            evaluate_model()
        elif choice == '4':
            make_predictions()
        elif choice == '5':
            run_complete_pipeline()
        elif choice == '6':
            print("Exiting program. Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

def explore_data():
    """Explore the diabetes dataset"""
    print("\n" + "="*60)
    print("DATA EXPLORATION")
    print("="*60)
    
    # Check if data directory exists
    data_path = 'data/diabetes.csv'
    if not os.path.exists(data_path):
        print(f"Warning: Data file not found at {data_path}")
        print("Please ensure you have 'data/diabetes.csv' file.")
        create_data = input("Do you want to create a sample dataset? (y/n): ").lower()
        if create_data == 'y':
            create_sample_dataset()
            print("Sample dataset created. Please run exploration again.")
            return
        else:
            print("Cannot explore data without dataset.")
            return
    
    try:
        loader = DataLoader()
        data = loader.load_data()
        
        if data is not None:
            print("\nDataset Information:")
            print(f"Shape: {data.shape}")
            print(f"\nFirst 5 rows:")
            print(data.head())
            print(f"\nData types:")
            print(data.dtypes)
            print(f"\nSummary statistics:")
            print(data.describe())
            print(f"\nMissing values:")
            print(data.isnull().sum().sum())
            
            loader.get_class_distribution()
    except Exception as e:
        print(f"Error exploring data: {e}")

def train_new_model():
    """Train a new model"""
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    # Check if data exists
    if not os.path.exists('data/diabetes.csv'):
        print("Error: No data found. Please load or create dataset first.")
        return
    
    try:
        train_pipeline()
        print("\nTraining completed!")
    except Exception as e:
        print(f"Error during training: {e}")

def evaluate_model():
    """Evaluate an existing model"""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Check if model exists
    model_path = 'models/best_diabetes_model.pkl'
    if not os.path.exists(model_path):
        print("Error: No trained model found.")
        print("Please train a model first (Option 2) or run complete pipeline (Option 5).")
        return
    
    try:
        run_evaluation()
    except Exception as e:
        print(f"Error during evaluation: {e}")

def make_predictions():
    """Make predictions using trained model"""
    print("\n" + "="*60)
    print("MAKE PREDICTIONS")
    print("="*60)
    
    # Check if model exists
    model_path = 'models/best_diabetes_model.pkl'
    if not os.path.exists(model_path):
        print("Error: No trained model found.")
        print("Please train a model first (Option 2) or run complete pipeline (Option 5).")
        return
    
    try:
        predictor = DiabetesPredictor()
        
        print("\nEnter patient details for prediction:")
        print("(Enter values, press Enter for each)")
        
        patient_data = {}
        features = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
        
        for feature in features:
            while True:
                try:
                    value = input(f"{feature}: ").strip()
                    if value == "":
                        print(f"Warning: No value entered for {feature}. Using 0.")
                        value = "0"
                    patient_data[feature] = float(value)
                    break
                except ValueError:
                    print(f"Invalid input. Please enter a numeric value for {feature}.")
        
        print("\n" + "-"*40)
        print("Patient Data Summary:")
        for key, value in patient_data.items():
            print(f"{key}: {value}")
        print("-"*40)
        
        result = predictor.predict_single(patient_data)
        
        if result:
            print("\n" + "="*50)
            print("PREDICTION RESULT")
            print("="*50)
            print(f"Status: {result['interpretation']}")
            print(f"Diabetes Probability: {result['probability']:.1%}")
            print("="*50)
            
            if result['prediction'] == 1:
                print("\n⚠️  RECOMMENDATION: Please consult with a healthcare professional.")
            else:
                print("\n✅ RECOMMENDATION: Maintain healthy lifestyle habits.")
            
            # Show feature importance
            importance = predictor.get_feature_importance()
            if importance is not None:
                print("\nTop features influencing this prediction:")
                print(importance.to_string(index=False))
    
    except Exception as e:
        print(f"Error during prediction: {e}")

def run_complete_pipeline():
    """Run complete training and evaluation pipeline"""
    print("\n" + "="*60)
    print("COMPLETE PIPELINE EXECUTION")
    print("="*60)
    
    # Check if data exists
    if not os.path.exists('data/diabetes.csv'):
        print("Error: No data found.")
        create_data = input("Do you want to create a sample dataset? (y/n): ").lower()
        if create_data == 'y':
            create_sample_dataset()
        else:
            print("Cannot run pipeline without data.")
            return
    
    try:
        # Step 1: Explore data
        print("\nStep 1: Exploring data...")
        explore_data()
        
        # Step 2: Train model
        print("\n" + "="*60)
        print("Step 2: Training model...")
        train_new_model()
        
        # Step 3: Evaluate model
        print("\n" + "="*60)
        print("Step 3: Evaluating model...")
        evaluate_model()
        
        print("\nComplete pipeline executed successfully!")
    
    except Exception as e:
        print(f"Error in complete pipeline: {e}")

def create_sample_dataset():
    """Create a sample diabetes dataset"""
    sample_data = '''Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
6,148,72,35,0,33.6,0.627,50,1
1,85,66,29,0,26.6,0.351,31,0
8,183,64,0,0,23.3,0.672,32,1
1,89,66,23,94,28.1,0.167,21,0
0,137,40,35,168,43.1,2.288,33,1
5,116,74,0,0,25.6,0.201,30,0
3,78,50,32,88,31,0.248,26,1
10,115,0,0,0,35.3,0.134,29,0
2,197,70,45,543,30.5,0.158,53,1
8,125,96,0,0,0,0.232,54,1
4,110,92,0,0,37.6,0.191,30,0
10,168,74,0,0,38,0.537,34,1
10,139,80,0,0,27.1,1.441,57,0
1,189,60,23,846,30.1,0.398,59,1
5,166,72,19,175,25.8,0.587,51,1
7,100,0,0,0,30,0.484,32,1
0,118,84,47,230,45.8,0.551,31,1
7,107,74,0,0,29.6,0.254,31,1
1,103,30,38,83,43.3,0.183,33,0
1,115,70,30,96,34.6,0.529,32,1
3,126,88,41,235,39.3,0.704,27,0
8,99,84,0,0,35.4,0.388,50,0
7,196,90,0,0,39.8,0.451,41,1
9,119,80,35,0,29,0.263,29,1
11,143,94,33,146,36.6,0.254,51,1
10,125,70,26,115,31.1,0.205,41,1
7,147,76,0,0,39.4,0.257,43,1
1,97,66,15,140,23.2,0.487,22,0
13,145,82,19,110,22.2,0.245,57,0
5,117,92,0,0,34.1,0.337,38,0'''
    
    os.makedirs('data', exist_ok=True)
    with open('data/diabetes.csv', 'w') as f:
        f.write(sample_data)
    
    print("Sample dataset created at 'data/diabetes.csv'")

if __name__ == "__main__":
    main()