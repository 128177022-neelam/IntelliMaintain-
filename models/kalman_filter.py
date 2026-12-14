import numpy as np

def standard_kalman_filter(values, process_var=1e-4, measurement_var=0.05):
    """Scalar random-walk Kalman filter."""
    z = np.asarray(values, dtype=float)
    estimates = np.zeros(len(z), dtype=float)

    x = z[0]
    p = 1.0
    q = float(process_var)
    r = float(measurement_var)

    for i, measurement in enumerate(z):
        p_pred = p + q
        gain = p_pred / (p_pred + r)
        x = x + gain * (measurement - x)
        p = (1.0 - gain) * p_pred
        estimates[i] = x

    return estimates
