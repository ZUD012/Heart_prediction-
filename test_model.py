import joblib
import pandas as pd

try:
    model = joblib.load("KNN_heart.pkl")
except FileNotFoundError:
    model = joblib.load("rf_heart.pkl")

scaler = joblib.load("scaler_heart.pkl")
expected_columns = joblib.load("colmns_heart.pkl")

def get_prediction(age, sex, chest_pain, resting_bp, cholesterol, fasting_bs, resting_ecg, max_hr, exercise_angina, oldpeak, st_slope):
    sex_map = {"Male": "M", "Female": "F"}
    cp_map = {"Typical Angina": "TA", "Atypical Angina": "ATA", "Non-anginal Pain": "NAP", "Asymptomatic": "ASY"}
    ecg_map = {"Normal": "Normal", "ST-T wave abnormality": "ST", "Left ventricular hypertrophy": "LVH"}
    ea_map = {"Yes": "Y", "No": "N"}
    slope_map = {"Upsloping": "Up", "Flat": "Flat", "Downsloping": "Down"}

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex_map[sex]: 1,
        'ChestPainType_' + cp_map[chest_pain]: 1,
        'RestingECG_' + ecg_map[resting_ecg]: 1,
        'ExerciseAngina_' + ea_map[exercise_angina]: 1,
        'ST_Slope_' + slope_map[st_slope]: 1
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    
    # We will output prediction and probabilities to see what the model thinks
    prediction = model.predict(scaled_input)[0]
    probabilities = model.predict_proba(scaled_input)[0]
    return prediction, probabilities

print("--- TESTING DIFFERENT PROFILES ---")

print("\n1) Very Healthy Profile (Young Female, Good Vitals, No Chest Pain):")
# Age 25, Female, Atypical Angina (ATA), BP 110, Chol 160, Fasting BS 0, ECG Normal, Max HR 180, No Ex Angina, Oldpeak 0.0, Slope Up
p1, prob1 = get_prediction(25, "Female", "Atypical Angina", 110, 160, 0, "Normal", 180, "No", 0.0, "Upsloping")
print(f"Prediction: {'High Risk' if p1 == 1 else 'Low Risk'}")
print(f"Probabilities (0: Low, 1: High): {prob1}")

print("\n2) Medium Risk Profile (Middle-Aged Male, Borderline Vitals):")
# Age 50, Male, Non-anginal Pain (NAP), BP 130, Chol 220, Fasting BS 0, ECG Normal, Max HR 140, Yes Ex Angina, Oldpeak 1.5, Slope Flat
p2, prob2 = get_prediction(50, "Male", "Non-anginal Pain", 130, 220, 0, "Normal", 140, "Yes", 1.5, "Flat")
print(f"Prediction: {'High Risk' if p2 == 1 else 'Low Risk'}")
print(f"Probabilities: {prob2}")

print("\n3) High Risk Profile (Older Male, Poor Vitals, Asymptomatic Chest Pain):")
# Age 70, Male, Asymptomatic (ASY), BP 160, Chol 280, Fasting BS 1, ECG ST-T wave, Max HR 100, Yes Ex Angina, Oldpeak 4.0, Slope Downsloping
p3, prob3 = get_prediction(70, "Male", "Asymptomatic", 160, 280, 1, "Left ventricular hypertrophy", 100, "Yes", 4.0, "Downsloping")
print(f"Prediction: {'High Risk' if p3 == 1 else 'Low Risk'}")
print(f"Probabilities: {prob3}")
