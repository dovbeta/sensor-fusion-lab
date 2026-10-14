"""Linear Kalman filter with a constant-velocity (CV) motion model, 2D.

State vector
------------
``x = [px, py, vx, vy]`` - position [m] and velocity [m/s]. The filter keeps
a *mean* ``x`` (best guess) and a *covariance* ``P`` (4x4): how unsure it is
about each component and how those uncertainties are linked. The diagonal of
``P`` holds variances (std^2); e.g. ``sqrt(P[0, 0])`` is the 1-sigma
uncertainty of ``px`` in metres. Off-diagonal terms say "if my x-position is
too large, my x-velocity is probably too large as well".

Predict (time update)
---------------------
Move the estimate forward by ``dt`` seconds assuming constant velocity::

    x' = F x                 F = [[1, 0, dt, 0],
    P' = F P F^T + Q              [0, 1, 0, dt],
                                  [0, 0, 1,  0],
                                  [0, 0, 0,  1]]

``F P F^T`` carries existing uncertainty forward (velocity uncertainty turns
into growing position uncertainty). ``Q`` is the *process noise*: how much the
real object may deviate from constant velocity during ``dt`` (turns,
accelerations). We use the "white-noise acceleration" model: per axis,
``Q = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]``, where ``q`` [m^2/s^3] is the
power of random acceleration. Large ``q``: "objects maneuver a lot" - the
filter trusts its prediction less and follows measurements more closely.

Update (measurement update)
---------------------------
A position measurement ``z`` with covariance ``R`` arrives. ``H`` picks
position out of the state (we measure px, py but not velocity)::

    y = z - H x'             innovation: measured minus predicted
    S = H P' H^T + R         its expected covariance (prediction + sensor)
    K = P' H^T S^-1          Kalman gain: how far to move towards z
    x = x' + K y
    P = (I - K H) P' (I - K H)^T + K R K^T      (Joseph form: stays symmetric
                                                 and positive definite)

If the prediction is uncertain (large ``P'``) compared with the sensor (small
``R``), ``K`` is close to 1 and the estimate jumps to the measurement. If the
sensor is noisy, ``K`` is small and the estimate barely moves. Velocity is
never measured, yet it is corrected through the off-diagonal terms of ``P'``.

NIS (normalised innovation squared) ``y^T S^-1 y`` measures how surprising a
measurement is. With a correct model it follows a chi-square distribution
with 2 degrees of freedom (mean 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
IDENTITY = np.eye(4)


def transition_matrix(dt: float) -> np.ndarray:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def process_noise(dt: float, q: float) -> np.ndarray:
    """White-noise-acceleration process noise for one step of ``dt`` s."""
    block = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = block  # x-axis: px, vx
    Q[np.ix_([1, 3], [1, 3])] = block  # y-axis: py, vy
    return Q


def predict(x: np.ndarray, P: np.ndarray, dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    if dt < 0:
        raise ValueError(f"cannot predict backwards in time (dt = {dt})")
    F = transition_matrix(dt)
    return F @ x, F @ P @ F.T + process_noise(dt, q)


@dataclass(frozen=True, slots=True)
class UpdateResult:
    x: np.ndarray  # posterior mean
    P: np.ndarray  # posterior covariance
    innovation: np.ndarray  # y = z - H x_prior
    S: np.ndarray  # innovation covariance
    K: np.ndarray  # Kalman gain (4x2)
    nis: float  # y^T S^-1 y


def update(x: np.ndarray, P: np.ndarray, z: np.ndarray, R: np.ndarray) -> UpdateResult:
    y = z - H @ x
    S = H @ P @ H.T + R
    S_inv = np.linalg.inv(S)
    K = P @ H.T @ S_inv
    I_KH = IDENTITY - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)  # remove rounding asymmetry
    return UpdateResult(x=x + K @ y, P=P_new, innovation=y, S=S, K=K, nis=float(y @ S_inv @ y))


def initial_state(z: np.ndarray, R: np.ndarray, velocity_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Start a track from a single position measurement.

    Position = the measurement (uncertainty = the sensor's R). Velocity is
    unknown: assume 0 with a large standard deviation, so the first few
    updates can quickly correct it.
    """
    x = np.array([z[0], z[1], 0.0, 0.0])
    P = np.zeros((4, 4))
    P[:2, :2] = R
    P[2, 2] = P[3, 3] = velocity_std**2
    return x, P
