# Tourism Package Prediction (Visit with Us)

Predicts whether a customer will buy the **Wellness Tourism Package** (`ProdTaken`: 1 = yes, 0 = no), so the sales team can contact likely buyers first.
A GitHub Actions pipeline cleans the data, trains and tunes the model and commits it to the repo. A Streamlit app uses the model for predictions.

## Repository structure
```
.github/workflows/pipeline.yml      CI/CD pipeline (runs on every push to main)
tourism_project/
  data/tourism.csv                  dataset (4,128 customers)
  model_building/
    data_register.py                checks expected columns, prints a data summary
    prep.py                         cleans data, 80/20 stratified train/test split
    train.py                        XGBoost + GridSearchCV, MLflow tracking, saves the model
  deployment/
    app.py                          Streamlit app
    requirements.txt                app dependencies (Streamlit Community Cloud)
    best_model.joblib               trained model, committed by the pipeline
  requirements.txt                  pipeline dependencies
```

## Pipeline
Three jobs run in order on every push to `main`:
1. `register-dataset`: checks the columns and prints a summary
2. `data-prep`: cleans the data and uploads the train/test splits as the `data-splits` artifact
3. `model-training`: tunes the model, logs to MLflow, tests the saved model and commits `best_model.joblib` to `main`

## Run locally (Python 3.11, from the repo root)
```
pip install -r tourism_project/requirements.txt
python tourism_project/model_building/data_register.py
python tourism_project/model_building/prep.py
MLFLOW_TRACKING_URI=file:./mlruns python tourism_project/model_building/train.py
pip install -r tourism_project/deployment/requirements.txt
streamlit run tourism_project/deployment/app.py
```

## Live app
TODO(Pharthav): add the Streamlit Community Cloud URL after deployment.
