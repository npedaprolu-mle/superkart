
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
from huggingface_hub import HfApi, create_repo, hf_hub_download
import json
import os

# Get HF_USERNAME from environment variable (set in GitHub Actions secrets)
HF_USERNAME = os.getenv("HF_USERNAME")
if not HF_USERNAME:
    raise ValueError("HF_USERNAME environment variable not set. Please set it in GitHub Secrets.")

# Initialize HfApi
api = HfApi(token=os.getenv("HF_TOKEN"))

# Define repository IDs
DATASET_REPO_ID = f"{HF_USERNAME}/superkart"
MODEL_REPO_ID = f"{HF_USERNAME}/superkart-sales-forecaster"

# --- 1. Load Prepared Data from Hugging Face ---
print(f"Downloading processed data from {DATASET_REPO_ID}...")

temp_data_dir = "./temp_hf_data_for_train"
os.makedirs(temp_data_dir, exist_ok=True)

# Download data files
Xtrain_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="Xtrain.csv", repo_type="dataset", local_dir=temp_data_dir, local_dir_use_symlinks=False)
Xtest_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="Xtest.csv", repo_type="dataset", local_dir=temp_data_dir, local_dir_use_symlinks=False)
ytrain_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="ytrain.csv", repo_type="dataset", local_dir=temp_data_dir, local_dir_use_symlinks=False)
ytest_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="ytest.csv", repo_type="dataset", local_dir=temp_data_dir, local_dir_use_symlinks=False)

Xtrain = pd.read_csv(Xtrain_path)
Xtest = pd.read_csv(Xtest_path)
ytrain = pd.read_csv(ytrain_path).squeeze()
ytest = pd.read_csv(ytest_path).squeeze()

print("Data loaded successfully.")
print(f"Xtrain shape: {Xtrain.shape}")

# --- 2. Define Model and Parameters ---
model = RandomForestRegressor(random_state=42)
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}

# --- 3. Tune the Model ---
print("Starting GridSearchCV for hyperparameter tuning...")
grid_search = GridSearchCV(estimator=model, param_grid=param_grid,
                           cv=3, n_jobs=-1, verbose=2, scoring='r2')
grid_search.fit(Xtrain, ytrain)
best_model = grid_search.best_estimator_

print(f"Best parameters found: {grid_search.best_params_}")
print(f"Best R2 score from cross-validation: {grid_search.best_score_:.4f}")
print("Model tuning complete. Best model selected.")

# --- 4. Evaluate Model Performance ---
print("Evaluating model performance...")
y_pred = best_model.predict(Xtest)
r2 = r2_score(ytest, y_pred)
mae = mean_absolute_error(ytest, y_pred)
mse = mean_squared_error(ytest, y_pred)
rmse = np.sqrt(mse)

print(f"Model Evaluation on Test Set:")
print(f"R-squared (R2): {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# --- 5. Register the Best Model in Hugging Face Model Hub ---
print("Registering model and metrics on Hugging Face Model Hub...")
model_dir = "./model_output_for_train_script"
os.makedirs(model_dir, exist_ok=True)

# Save the best model
model_filename = os.path.join(model_dir, "random_forest_regressor.joblib")
joblib.dump(best_model, model_filename)
print(f"Model saved to {model_filename}")

# Save evaluation metrics
metrics = {
    "r2_score": r2,
    "mae": mae,
    "mse": mse,
    "rmse": rmse,
    "best_params": grid_search.best_params_,
    "best_cross_val_r2": grid_search.best_score_
}
metrics_filename = os.path.join(model_dir, "metrics.json")
with open(metrics_filename, "w") as f:
    json.dump(metrics, f, indent=4)
print(f"Metrics saved to {metrics_filename}")

# Create or get the model repository
try:
    api.repo_info(repo_id=MODEL_REPO_ID, repo_type="model")
    print(f"Model repository '{MODEL_REPO_ID}' already exists. Updating it.")
except Exception:
    print(f"Model repository '{MODEL_REPO_ID}' not found. Creating new repository...")
    create_repo(repo_id=MODEL_REPO_ID, repo_type="model", private=False)
    print(f"Model repository '{MODEL_REPO_ID}' created.")

# Upload the model and metrics
api.upload_folder(
    folder_path=model_dir,
    repo_id=MODEL_REPO_ID,
    repo_type="model",
    commit_message="Update trained RandomForestRegressor model and evaluation metrics via CI/CD"
)
print(f"Model and metrics uploaded to Hugging Face Model Hub: {MODEL_REPO_ID}")

# Clean up temporary data directory
import shutil
shutil.rmtree(temp_data_dir)
shutil.rmtree(model_dir)
print("Temporary directories cleaned up.")
