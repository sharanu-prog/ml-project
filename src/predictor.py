"""
Predictor Utility for Fertilizer Recommendation System
Handles loading the trained Random Forest model and JSON encoder mappings,
performs inference, and matches predicted fertilizers to rich agronomical guides.
"""

import os
import json
import pickle
import pandas as pd

# Rich agronomical database for recommended fertilizers to display in the UI
FERTILIZER_GUIDE = {
    'Urea': {
        'name': 'Urea (46-0-0)',
        'type': 'Nitrogenous Fertilizer',
        'composition': '46% Nitrogen (N), 0% Phosphorus (P), 0% Potassium (K)',
        'color': '#2ec4b6',
        'badge': 'High Nitrogen Boost',
        'description': (
            "Urea is the most common nitrogenous fertilizer. It provides a massive boost of Nitrogen, "
            "which is essential for chlorophyll production, giving plants their vibrant green color "
            "and supporting rapid vegetative and stem growth."
        ),
        'when_to_use': (
            "Apply when the crop shows signs of nitrogen deficiency (yellowing older leaves, stunted growth). "
            "Typically applied during the vegetative/growth phase of crops like Paddy, Wheat, and Maize."
        ),
        'dosage': "Generally 40-100 kg per acre depending on soil health, split into 2-3 applications.",
        'tips': "Apply on damp soil (not waterlogged) and mix slightly into the soil to prevent Nitrogen volatilization into the air."
    },
    'DAP': {
        'name': 'DAP (Di-Ammonium Phosphate 18-46-0)',
        'type': 'Phosphatic Fertilizer',
        'composition': '18% Nitrogen (N), 46% Phosphorus (P), 0% Potassium (K)',
        'color': '#ff9f1c',
        'badge': 'Root & Early Growth Boost',
        'description': (
            "DAP is a highly concentrated source of Phosphorus and Nitrogen. It is exceptional for promoting "
            "vigorous root establishment, early seedling vigor, and strong plant development."
        ),
        'when_to_use': (
            "Best applied at the time of sowing or transplanting (basal application) so that the young roots "
            "have immediate access to Phosphorus for rapid cell division."
        ),
        'dosage': "Typically 50-75 kg per acre applied during sowing.",
        'tips': "Place the fertilizer slightly below or to the side of the seed to avoid direct seed burn while ensuring easy root access."
    },
    '14-35-14': {
        'name': 'NPK Complex (14-35-14)',
        'type': 'Complex NPK Fertilizer',
        'composition': '14% Nitrogen (N), 35% Phosphorus (P), 14% Potassium (K)',
        'color': '#3a86c8',
        'badge': 'High Phosphorus Complex',
        'description': (
            "A premium complex fertilizer heavy in Phosphorus but with solid balanced doses of Nitrogen "
            "and Potassium. It is excellent for deep rooting and improving crop resistance to diseases and drought."
        ),
        'when_to_use': (
            "Highly recommended for tuber crops (Ginger, Potato), legumes (Gram, Pulses), and oilseeds. "
            "Usually applied as a basal dose during soil preparation."
        ),
        'dosage': "60-90 kg per acre depending on crop requirement.",
        'tips': "Perfect for clayey and loamy soils where Potassium availability is moderate but high Phosphorus is needed."
    },
    '28-28': {
        'name': 'Ammonium Phosphate Sulphate (28-28-0)',
        'type': 'Nitrogen-Phosphorus Complex',
        'composition': '28% Nitrogen (N), 28% Phosphorus (P), 0% Potassium (K)',
        'color': '#9b5de5',
        'badge': 'Balanced Vegetative & Rooting',
        'description': (
            "A highly soluble fertilizer providing equal, high proportions of Nitrogen and Phosphorus. "
            "It is highly suitable for soils that have high natural Potassium but suffer from deficient N and P."
        ),
        'when_to_use': (
            "Excellent for mid-stage top dressing of cereal crops and crops requiring moderate-to-high "
            "levels of both N and P during active vegetative growth."
        ),
        'dosage': "50-80 kg per acre in split doses.",
        'tips': "Particularly useful in soils with high potassium retention, such as certain black and loamy soils."
    },
    '17-17-17': {
        'name': 'Balanced NPK (17-17-17)',
        'type': 'Standard Balanced Complex',
        'composition': '17% Nitrogen (N), 17% Phosphorus (P), 17% Potassium (K)',
        'color': '#f15bb5',
        'badge': 'All-Round Nutrition',
        'description': (
            "A fully balanced multi-nutrient complex. It supplies equal parts of Nitrogen, Phosphorus, "
            "and Potassium, helping maintain general plant health, root stability, and robust fruiting/flowering."
        ),
        'when_to_use': (
            "Ideal for general maintenance and standard soil requirements. Highly recommended for cash crops "
            "like Cotton, Tobacco, and high-yielding cereals."
        ),
        'dosage': "80-120 kg per acre, split between basal and top-dressing phases.",
        'tips': "Ensure even distribution across the field to encourage uniform growth."
    },
    '20-20': {
        'name': 'Ammonium Phosphate (20-20-0)',
        'type': 'N-P Complex',
        'composition': '20% Nitrogen (N), 20% Phosphorus (P), 0% Potassium (K)',
        'color': '#00bbf9',
        'badge': 'Moderate N-P Balanced',
        'description': (
            "A water-soluble complex fertilizer containing equal proportions of Nitrogen and Phosphorus. "
            "It supports initial starter requirements and general plant development in potassium-rich soils."
        ),
        'when_to_use': (
            "Apply during vegetative and early flowering stages. Great for Maize, Wheat, and sugarcane vegetative phase."
        ),
        'dosage': "60-100 kg per acre.",
        'tips': "Incorporate well into soil to prevent surface run-off during heavy rains."
    },
    '10-26-26': {
        'name': 'High Potassium NPK (10-26-26)',
        'type': 'Potash-Rich Complex',
        'composition': '10% Nitrogen (N), 26% Phosphorus (P), 26% Potassium (K)',
        'color': '#e63946',
        'badge': 'High Potassium & Phosphorous',
        'description': (
            "A complex fertilizer offering high doses of Potassium and Phosphorus with a starter amount of Nitrogen. "
            "Potassium is vital for grain filling, starch creation, fruit sizing, and stress tolerance, while "
            "Phosphorus aids root growth."
        ),
        'when_to_use': (
            "Highly recommended during early development and pre-fruiting stages of potassium-demanding crops "
            "like Groundnuts, Ginger, Potato, and Tobacco."
        ),
        'dosage': "50-80 kg per acre as a basal dose or early top-dressing.",
        'tips': "Excellent for sandy soils where potassium tends to leach out easily."
    }
}

class FertilizerPredictor:
    def __init__(self, model_dir="models"):
        self.model_path = os.path.join(model_dir, "fertilizer_model.pkl")
        self.mappings_path = os.path.join(model_dir, "encoder_mappings.json")
        self.model = None
        self.mappings = None
        
        self.load_resources()
        
    def load_resources(self):
        # Load mappings
        if os.path.exists(self.mappings_path):
            with open(self.mappings_path, 'r') as f:
                self.mappings = json.load(f)
        else:
            print(f"Warning: Encoders file not found at {self.mappings_path}")
            
        # Load model
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
        else:
            print(f"Warning: Model file not found at {self.model_path}")

    @property
    def is_ready(self):
        return self.model is not None and self.mappings is not None

    def predict(self, temp, humidity, moisture, soil_type, crop_type, n, k, p):
        if not self.is_ready:
            raise RuntimeError("Model or Mappings have not been successfully loaded.")
            
        # Map categorical strings to encoded integers
        try:
            encoded_soil = self.mappings['Soil Type'][soil_type]
            encoded_crop = self.mappings['Crop Type'][crop_type]
        except KeyError as e:
            raise ValueError(f"Invalid category value provided: {e}")
            
        # Create DataFrame with exact column names from training
        # Features: Temperature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Potassium, Phosphorous
        input_data = pd.DataFrame([{
            'Temperature': float(temp),
            'Humidity': float(humidity),
            'Moisture': float(moisture),
            'Soil Type': int(encoded_soil),
            'Crop Type': int(encoded_crop),
            'Nitrogen': int(n),
            'Potassium': int(k),
            'Phosphorous': int(p)
        }])
        
        # Predict class index
        class_idx = int(self.model.predict(input_data)[0])
        
        # Map back to string name
        # The key in mappings['Fertilizer Name Inverse'] will be a string due to JSON serialization
        fertilizer_name = self.mappings['Fertilizer Name Inverse'][str(class_idx)]
        
        # Get probability distributions
        probs = self.model.predict_proba(input_data)[0]
        confidence = float(probs[class_idx])
        
        # Build confidence list for UI visualization
        confidence_details = {}
        for idx_str, fert_name in self.mappings['Fertilizer Name Inverse'].items():
            confidence_details[fert_name] = float(probs[int(idx_str)])
            
        # Retrieve agronomical guide details
        guide = FERTILIZER_GUIDE.get(fertilizer_name, {
            'name': fertilizer_name,
            'type': 'Unknown type',
            'composition': 'N-P-K composition details unavailable',
            'color': '#6c757d',
            'badge': 'Standard Fertilizer',
            'description': 'Recommended fertilizer description.',
            'when_to_use': 'Agronomical advice on timing.',
            'dosage': 'Dosage details.',
            'tips': 'Agri tips.'
        })
        
        return {
            'fertilizer': fertilizer_name,
            'confidence': confidence,
            'all_probabilities': confidence_details,
            'guide': guide
        }

if __name__ == "__main__":
    # Quick debug test
    predictor = FertilizerPredictor()
    if predictor.is_ready:
        try:
            res = predictor.predict(
                temp=28, humidity=60, moisture=40,
                soil_type='Black', crop_type='Cotton',
                n=10, k=25, p=55
            )
            print("Test prediction successful!")
            print("Recommendation:", res['fertilizer'])
            print("Confidence:", res['confidence'])
        except Exception as e:
            print("Test prediction error:", e)
    else:
        print("Test failed: Predictor is not ready (run data_generator.py and train.py first).")
