import joblib
m = joblib.load("models/final_model.joblib")
print(m["features"])
