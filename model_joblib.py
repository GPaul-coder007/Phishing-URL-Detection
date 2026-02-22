import joblib, pickle

broken = joblib.load("model.joblib")

# If it's a class, instantiate it — won't work without original training data
# So instead, try pickle directly:
with open("model.pkl", "wb") as f:
    pickle.dump(broken, f)
    