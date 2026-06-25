import joblib
import numpy as np

# Load models
speech_model = joblib.load("speech_xgb.pkl")
hand_model = joblib.load("handwriting_xgb.pkl")

# Example feature vectors
speech_features = np.random.rand(1, 65)
hand_features = np.random.rand(1, 100)

speech_prob = speech_model.predict_proba(speech_features)[0][1]
hand_prob = hand_model.predict_proba(hand_features)[0][1]

final_prob = 0.6 * speech_prob + 0.4 * hand_prob

# Classification
if final_prob >= 0.5:
    prediction = "Alzheimer's"
else:
    prediction = "Healthy"

print(f"Speech Probability: {speech_prob:.4f}")
print(f"Handwriting Probability: {hand_prob:.4f}")
print(f"Final Probability: {final_prob:.4f}")
print(f"Prediction: {prediction}")

