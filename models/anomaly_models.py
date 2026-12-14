import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def robust_threshold(values, multiplier=3.5):
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    sigma = 1.4826 * mad
    if sigma < 1e-12:
        return float(np.quantile(np.abs(values - med), 0.99))
    return float(med + multiplier * sigma)


def run_anomaly_models(features, contamination=0.01, train_fraction=0.70, calibration_fraction=0.15):
    """Chronological unsupervised modelling. Calibration threshold is not fit on training errors."""
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or len(x) < 100:
        raise ValueError("At least 100 rows of multivariate sensor data are required.")
    if not np.isfinite(x).all():
        raise ValueError("Anomaly-model features contain missing or infinite values.")
    n = len(x)
    train_end = max(50, int(n * train_fraction))
    cal_end = max(train_end + 20, int(n * (train_fraction + calibration_fraction)))
    cal_end = min(cal_end, n - 10)
    if train_end >= cal_end or cal_end >= n:
        raise ValueError("Dataset is too small for chronological train/calibration/test splits.")
    scaler = StandardScaler().fit(x[:train_end])
    xs = scaler.transform(x)
    train = xs[:train_end]
    calibration = xs[train_end:cal_end]

    isolation = IsolationForest(n_estimators=150, contamination=contamination, random_state=42, n_jobs=-1)
    isolation.fit(train)
    isolation_scores = -isolation.score_samples(xs)
    iso_cal_scores = isolation_scores[train_end:cal_end]
    iso_threshold = float(np.quantile(iso_cal_scores, 1.0 - contamination))
    isolation_flags = isolation_scores > iso_threshold

    autoencoder = MLPRegressor(hidden_layer_sizes=(8, 2, 8), activation="relu", solver="adam",
                               max_iter=300, early_stopping=True, random_state=42,
                               validation_fraction=0.15, n_iter_no_change=20)
    autoencoder.fit(train, train)
    cal_recon = autoencoder.predict(calibration)
    cal_error = np.mean((calibration - cal_recon) ** 2, axis=1)
    all_recon = autoencoder.predict(xs)
    reconstruction_error = np.mean((xs - all_recon) ** 2, axis=1)
    ae_threshold = float(np.quantile(cal_error, 0.99))
    autoencoder_flags = reconstruction_error > ae_threshold

    return {
        "isolation_flags": isolation_flags,
        "isolation_scores": isolation_scores,
        "isolation_threshold": iso_threshold,
        "autoencoder_flags": autoencoder_flags,
        "reconstruction_error": reconstruction_error,
        "autoencoder_threshold": ae_threshold,
        "scaler": scaler,
        "isolation_model": isolation,
        "autoencoder_model": autoencoder,
        "split_indices": {"train_end": train_end, "calibration_end": cal_end},
        "calibration_rows": cal_end - train_end,
        "test_rows": n - cal_end,
    }
