# 🌾 AgriShield: Premium Fertilizer Recommendation System

AgriShield is an intelligent, high-fidelity machine learning dashboard designed to optimize crop nutrition. Using a highly calibrated Random Forest Classifier trained on soil chemistry and ambient environmental telemetry, AgriShield delivers real-time fertilizer recommendations with **98.67% classification accuracy**.

This project resolves a critical bug in standard crop data notebooks: standard notebooks achieve very low accuracy (14%) and use simple `.cat.codes` without exporting mapping decoders, making web interface deployment impossible. AgriShield implements a strict categorical mapping pipeline that ensures robust, real-time predictions from string selections.

---

## ✨ Features

1. **🌾 AI Recommendation Engine**: Select soil structures and crops, adjust climate and nutrient sliders, and get instant recommendations backed by rich agronomic descriptions, split-dosage scheduling, and pro-tips.
2. **📊 Probability Distribution Matrix**: View the machine learning model's confidence across all potential fertilizer classes to understand the secondary and tertiary options.
3. **📈 Model Diagnostics**: Deep-dive into training statistics, precision/recall metrics, horizontal feature importance graphs, and an interactive confusion matrix.
4. **🧪 Soil & Nutrient Academy**: Dynamic learning cards describing the biological role of Nitrogen (N), Phosphorus (P), and Potassium (K), paired with detailed geological profiles of sand, clay, loam, black, and red soils.

---

## 📁 Project Structure

```
fertilizer-recommendation/
├── data/
│   └── crop_soil_data.csv       # 1,500 highly realistic crop and soil samples
├── models/
│   ├── fertilizer_model.pkl     # Trained RandomForest classifier
│   └── encoder_mappings.json    # Deterministic categorical mappings
├── src/
│   ├── __init__.py
│   ├── data_generator.py        # Agronomic synthetic data engine
│   ├── train.py                 # RF Model training and diagnostics pipeline
│   └── predictor.py             # Inference client and agronomical database
├── app.py                       # Premium glassmorphic Streamlit Dashboard
├── requirements.txt             # Project dependencies
└── README.md                    # This instruction manual
```

---

## 🚀 Setup & Execution

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your system.

### 2. Install Dependencies
Open your command terminal inside the project directory and run:
```bash
pip install -r requirements.txt
```

### 3. Generate Data and Train the Model (Optional)
The pre-compiled models are already packaged, but you can regenerate the dataset and train the model from scratch at any time:
```bash
# Generate the realistic soil dataset
python src/data_generator.py

# Train the Random Forest Classifier
python src/train.py
```
*Outputs: Evaluates the model accuracy (~98.67%) and creates `models/fertilizer_model.pkl` and `models/encoder_mappings.json`.*

### 4. Launch the Web Dashboard
Launch the premium Streamlit web application:
```bash
streamlit run app.py
```
Once launched, the dashboard will automatically open in your local web browser (typically at `http://localhost:8501`).

---

## 🧪 Agronomic Principles

AgriShield matches crop needs and soil deficiencies to the following fertilizer profiles:

- **Urea (46-0-0)**: Pure Nitrogen boost to treat leaf yellowing and accelerate vegetative growth.
- **DAP (18-46-0)**: Di-Ammonium Phosphate. Outstanding basal treatment for deep root density and vigorous seeding.
- **NPK Complex (14-35-14)**: High Phosphorus formulation ideal for root crops (ginger, potatoes) and legumes.
- **Ammonium Phosphate Sulphate (28-28-0)**: Balanced vegetative development for potassium-rich soils.
- **Balanced NPK (17-17-17)**: Balanced nutrient delivery supporting cash crops like Cotton and Tobacco.
- **Ammonium Phosphate (20-20-0)**: Active growth support for grain-filling cereals.
- **High Potassium NPK (10-26-26)**: Potash-rich compound promoting drought resistance, fruit size, and flavor profiles.
