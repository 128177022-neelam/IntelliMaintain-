# IntelliMaintain

A Streamlit research prototype for industrial sensor-state estimation, unsupervised anomaly detection and anomaly-based early warnings.

## Important research scope

The supplied dataset does not contain confirmed failure labels in this project workflow. The application identifies unusual sensor behaviour; it does **not** claim to predict a confirmed failure, failure date, failure probability or remaining useful life.

The reconstruction model is currently an `MLPRegressor`-based reconstruction model (a lightweight autoencoder-style baseline), not a Keras deep Autoencoder. The first chronological training segment is not guaranteed to contain only healthy operation. Treat warnings as investigation priorities, not diagnoses.

## Project structure

- `app.py` — dark-themed Streamlit application and navigation
- `models/` — Standard and Adaptive Kalman filters and anomaly models
- `utils/` — preprocessing and analysis pipeline
- `data/` — default CSV dataset

## Run on Windows / VS Code

Open the `IntelliMaintain` folder in VS Code. In its terminal run:

```powershell
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If `.venv` does not exist, create it once:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Workflow

1. Choose the default dataset or upload a compatible CSV.
2. Choose an interactive analysis sample size and Isolation Forest sensitivity.
3. Select **Run analysis** in the sidebar.
4. Explore Overview, Sensor monitoring, Kalman laboratory, Anomaly centre, Model performance, Alerts & reports, and Data & settings.

## Method notes

- Data are sorted chronologically during preprocessing.
- Interactive sampling is for responsiveness; do not confuse it with full-data research evaluation.
- Anomaly models use chronological training, calibration and later test segments.
- The Autoencoder-style threshold is estimated from calibration reconstruction errors, not training reconstruction errors.
- MAE/RMSE describe signal estimation error, not fault-detection accuracy.
- Precision, recall, F1 and detection delay require valid ground-truth event labels.
