"""
Model Training Script for Fertilizer Recommendation System
Loads the crop and soil dataset, encodes categorical variables using a
reusable mapping dictionary, trains a RandomForestClassifier, evaluates
its performance, and exports the model and mappings.
"""

import os
import json
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_model(data_path="data/crop_soil_data.csv", model_dir="models"):
    # Ensure model directory exists
    os.makedirs(model_dir, exist_ok=True)
    
    # Load dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run data_generator.py first.")
        
    df = pd.read_csv(data_path)
    print("Dataset loaded successfully. Shape:", df.shape)
    
    # 1. Define strict deterministic category mappings
    soil_types = sorted(df['Soil Type'].unique())
    crop_types = sorted(df['Crop Type'].unique())
    fertilizer_names = sorted(df['Fertilizer Name'].unique())
    
    soil_mapping = {soil: idx for idx, soil in enumerate(soil_types)}
    crop_mapping = {crop: idx for idx, crop in enumerate(crop_types)}
    fertilizer_mapping = {fert: idx for idx, fert in enumerate(fertilizer_names)}
    
    # Save the mappings for Streamlit inference
    mappings = {
        'Soil Type': soil_mapping,
        'Crop Type': crop_mapping,
        'Fertilizer Name': fertilizer_mapping,
        # Inverse mapping is highly useful for inference
        'Fertilizer Name Inverse': {str(idx): fert for fert, idx in fertilizer_mapping.items()}
    }
    
    mapping_path = os.path.join(model_dir, "encoder_mappings.json")
    with open(mapping_path, 'w') as f:
        json.dump(mappings, f, indent=4)
    print(f"Category encoder mappings exported to {mapping_path}")
    
    # 2. Encode features
    df['Soil Type'] = df['Soil Type'].map(soil_mapping)
    df['Crop Type'] = df['Crop Type'].map(crop_mapping)
    df['Fertilizer Name'] = df['Fertilizer Name'].map(fertilizer_mapping)
    
    # Define features and target
    X = df.drop('Fertilizer Name', axis=1)
    y = df['Fertilizer Name']
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # 4. Initialize and Train Random Forest Classifier
    # High estimators and max depth for a robust, well-fitted decision boundary
    model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print(f"MODEL PERFORMANCE - Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("="*40)
    print("\nClassification Report:")
    # Map numeric labels to names in classification report
    target_names = [mappings['Fertilizer Name Inverse'][str(i)] for i in range(len(fertilizer_names))]
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # 6. Save the trained model pickle
    model_path = os.path.join(model_dir, "fertilizer_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Trained RandomForest model exported to {model_path}")
    
    # 7. Print Feature Importances
    importances = model.feature_importances_
    feature_names = X.columns
    print("\nFeature Importances:")
    for name, importance in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
        print(f" - {name}: {importance:.4f}")

if __name__ == "__main__":
    train_model()
