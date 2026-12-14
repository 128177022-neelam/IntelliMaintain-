import numpy as np

def adaptive_kalman_filter(
    values,
    initial_process_var=1e-4,
    initial_measurement_var=0.05,
    adaptation_rate=0.02,
    min_var=1e-8,
    max_var=10.0
):
    """
    Scalar adaptive Kalman filter.
    Measurement-noise variance is updated from squared innovations.
    This is an adaptive heuristic and should be validated experimentally.
    """
    z = np.asarray(values, dtype=float)
    estimates = np.zeros(len(z), dtype=float)
    innovation_history = np.zeros(len(z), dtype=float)
    r_history = np.zeros(len(z), dtype=float)

    x = z[0]
    p = 1.0
    q = float(initial_process_var)
    r = float(initial_measurement_var)
    alpha = float(adaptation_rate)

    for i, measurement in enumerate(z):
        p_pred = p + q
        innovation = measurement - x
        innovation_var = p_pred + r
        gain = p_pred / innovation_var

        x = x + gain * innovation
        p = max((1.0 - gain) * p_pred, min_var)

        # Adapt R using a smoothed estimate of innovation energy.
        observed_r = max(innovation**2 - p_pred, min_var)
        r = np.clip((1.0 - alpha) * r + alpha * observed_r, min_var, max_var)

        estimates[i] = x
        innovation_history[i] = innovation
        r_history[i] = r

    return estimates, innovation_history, r_history
