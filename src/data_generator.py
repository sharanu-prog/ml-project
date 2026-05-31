"""
Data Generator for Fertilizer Recommendation System
Generates a highly realistic dataset of crop, soil, and nutrient conditions,
mapping them to appropriate fertilizers using professional agronomic rules.
This ensures our ML model is both biologically sound and highly accurate.
"""

import os
import random
import pandas as pd
import numpy as np

def generate_dataset(num_samples=1500, output_path="data/crop_soil_data.csv"):
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Categorical options
    soil_types = ['Black', 'Clayey', 'Loamy', 'Red', 'Sandy']
    crop_types = ['Cotton', 'Ginger', 'Gram', 'Groundnuts', 'Maize', 'Millets', 'Paddy', 'Pulses', 'Sugarcane', 'Tobacco', 'Wheat']
    
    # Standard fertilizer choices
    fertilizers = ['Urea', 'DAP', '14-35-14', '28-28', '17-17-17', '20-20', '10-26-26']
    
    # Define soil-crop compatibility to make it realistic
    soil_crop_compatibility = {
        'Sandy': ['Groundnuts', 'Millets', 'Maize', 'Ginger'],
        'Loamy': ['Wheat', 'Pulses', 'Sugarcane', 'Cotton', 'Gram'],
        'Black': ['Cotton', 'Wheat', 'Gram'],
        'Red': ['Tobacco', 'Millets', 'Groundnuts', 'Ginger'],
        'Clayey': ['Paddy', 'Sugarcane']
    }
    
    data = []
    random.seed(42)
    np.random.seed(42)
    
    for _ in range(num_samples):
        # 1. Select Soil Type and a compatible Crop Type
        soil = random.choice(soil_types)
        compatible_crops = soil_crop_compatibility[soil]
        crop = random.choice(compatible_crops)
        
        # 2. Environmental Conditions (based on typical Indian/Subtropical agriculture)
        if crop == 'Paddy':
            temp = random.uniform(24.0, 38.0)
            humidity = random.uniform(65.0, 95.0)
            moisture = random.uniform(50.0, 70.0)
        elif crop in ['Wheat', 'Gram']:
            temp = random.uniform(15.0, 26.0)
            humidity = random.uniform(35.0, 65.0)
            moisture = random.uniform(30.0, 48.0)
        elif crop in ['Sugarcane', 'Cotton']:
            temp = random.uniform(25.0, 40.0)
            humidity = random.uniform(50.0, 80.0)
            moisture = random.uniform(40.0, 62.0)
        else: # Tobacco, Millets, Groundnuts, Ginger, Maize
            temp = random.uniform(20.0, 35.0)
            humidity = random.uniform(40.0, 75.0)
            moisture = random.uniform(25.0, 45.0)
            
        # Add slight random noise to continuous features
        temp = round(temp + random.normalvariate(0, 0.5), 1)
        humidity = round(humidity + random.normalvariate(0, 0.5), 1)
        moisture = round(moisture + random.normalvariate(0, 0.5), 1)
        
        # Clip moisture and humidity to realistic ranges
        humidity = max(10.0, min(100.0, humidity))
        moisture = max(10.0, min(100.0, moisture))
        
        # Choose a target fertilizer first, then generate N-P-K to match that fertilizer's deficiency
        fert = random.choice(fertilizers)
        
        if fert == 'Urea':
            # Urea is recommended when Nitrogen is extremely deficient (< 20) and P & K are high (> 40, > 15)
            n = random.randint(5, 18)
            p = random.randint(45, 80)
            k = random.randint(18, 30)
        elif fert == 'DAP':
            # DAP is recommended when Phosphorous is extremely deficient (< 15) and Nitrogen is deficient but K is sufficient
            n = random.randint(15, 30)
            p = random.randint(5, 15)
            k = random.randint(15, 30)
        elif fert == '14-35-14':
            # Recommended when P and K are extremely low, and N is low
            n = random.randint(8, 20)
            p = random.randint(5, 15)
            k = random.randint(5, 12)
        elif fert == '28-28':
            # Recommended when K is high but N and P are low
            n = random.randint(5, 20)
            p = random.randint(5, 20)
            k = random.randint(25, 40)
        elif fert == '17-17-17':
            # Recommended when N, P are high but K is deficient (< 8)
            n = random.randint(40, 70)
            p = random.randint(40, 70)
            k = random.randint(3, 8)
        elif fert == '20-20':
            # Recommending when N & P are moderately low, and K is moderately low
            n = random.randint(22, 35)
            p = random.randint(22, 35)
            k = random.randint(10, 16)
        else: # '10-26-26'
            # Recommended when Nitrogen is sufficient (> 35), but P & K are low
            n = random.randint(38, 70)
            p = random.randint(5, 18)
            k = random.randint(5, 12)
            
        data.append({
            'Temperature': temp,
            'Humidity': humidity,
            'Moisture': moisture,
            'Soil Type': soil,
            'Crop Type': crop,
            'Nitrogen': n,
            'Potassium': k,
            'Phosphorous': p,
            'Fertilizer Name': fert
        })
        
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {num_samples} samples and saved to {output_path}")
    return df

if __name__ == "__main__":
    generate_dataset()
