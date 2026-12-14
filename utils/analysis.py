import numpy as np
from models.kalman_filter import standard_kalman_filter
from models.adaptive_kalman import adaptive_kalman_filter
from models.anomaly_models import robust_threshold, run_anomaly_models
from utils.preprocessing import SENSOR_COLUMNS


def calculate_metrics(actual, estimated):
    error = np.asarray(actual) - np.asarray(estimated)
    return {"MAE": float(np.mean(np.abs(error))), "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "Residual variance": float(np.var(error))}


def run_full_analysis(df, contamination=0.01):
    data = df.copy().reset_index(drop=True)
    features = data[SENSOR_COLUMNS].astype(float).values
    anomaly = run_anomaly_models(features, contamination)
    results = {}
    for sensor in SENSOR_COLUMNS:
        values = data[sensor].to_numpy(dtype=float)
        std = standard_kalman_filter(values)
        ada, innovations, r_history = adaptive_kalman_filter(values)
        std_res = values - std
        ada_res = values - ada
        split = anomaly["split_indices"]["train_end"]
        cal_end = anomaly["split_indices"]["calibration_end"]
        std_threshold = robust_threshold(np.abs(std_res[split:cal_end]))
        ada_threshold = robust_threshold(np.abs(ada_res[split:cal_end]))
        results[sensor] = {
            "actual": values, "standard_estimate": std, "adaptive_estimate": ada,
            "standard_residual": std_res, "adaptive_residual": ada_res,
            "standard_flags": np.abs(std_res) > std_threshold,
            "adaptive_flags": np.abs(ada_res) > ada_threshold,
            "standard_threshold": std_threshold, "adaptive_threshold": ada_threshold,
            "adaptive_innovations": innovations, "adaptive_r": r_history,
            "standard_metrics": calculate_metrics(values, std),
            "adaptive_metrics": calculate_metrics(values, ada),
        }
    data["IsolationForest_Anomaly"] = anomaly["isolation_flags"]
    data["Autoencoder_Anomaly"] = anomaly["autoencoder_flags"]
    data["Residual_Anomaly"] = np.logical_or.reduce([results[s]["adaptive_flags"] for s in SENSOR_COLUMNS])
    evidence = data[["IsolationForest_Anomaly", "Autoencoder_Anomaly", "Residual_Anomaly"]].sum(axis=1)
    data["Anomaly_Evidence_Count"] = evidence
    data["Warning_Level"] = np.select([evidence >= 3, evidence == 2, evidence == 1],
                                      ["Critical", "Warning", "Watch"], default="Normal")
    return {"data": data, "sensor_results": results, "anomaly_output": anomaly}
