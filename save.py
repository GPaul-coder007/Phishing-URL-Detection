import xgboost as xgb
import model

# After fitting your model...
model.save_model("model.json")   # XGBoost native format — version-proof