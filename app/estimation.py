"""Timestamped image-space estimator: independent constant-velocity Kalman filters on
x_n, y_n (normalized bearing coords) and log box width. Predictions never refresh t_last_obs."""
import math

import numpy as np

from .types import RangeResult, StateEstimate


class _CV1D:
    def __init__(self, q, r):
        self.q, self.r = q, r
        self.x = np.zeros(2)
        self.P = np.diag([1.0, 1.0])

    def reset(self, p, p_var=None):
        self.x = np.array([p, 0.0])
        self.P = np.diag([p_var if p_var is not None else self.r, 1.0])

    def predict(self, dt):
        if dt <= 0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z):
        S = self.P[0, 0] + self.r
        return z - self.x[0], S

    def update(self, z):
        y, S = self.innovation(z)
        K = self.P[:, 0] / S
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, [1.0, 0.0])) @ self.P


class ImageStateFilter:
    def __init__(self, cfg, intr, range_provider):
        e = cfg["estimator"]
        self.intr = intr
        self.rp = range_provider
        self.gate = e["gate_sigma"]
        self.max_rejects = e["max_rejects"]
        self.fx_, self.fy_, self.fw_ = _CV1D(e["q_x"], e["r_x"]), _CV1D(e["q_x"], e["r_x"]), _CV1D(e["q_logw"], e["r_logw"])
        self.reset()

    def reset(self):
        self.init = False
        self.t_state = None
        self.t_last_obs = None
        self.rejects = 0
        self.out_of_order = 0

    def _to_meas(self, box):
        x, y, w, h = box
        u, v = x + w / 2.0, y + h / 2.0
        return (u - self.intr.cx) / self.intr.fx, (v - self.intr.cy) / self.intr.fy, math.log(max(w, 1.0))

    def _predict_to(self, t):
        dt = t - self.t_state
        for f in (self.fx_, self.fy_, self.fw_):
            f.predict(dt)
        self.t_state = t

    def update(self, obs):
        """Feed a REAL valid observation. Returns True if accepted."""
        if not obs.valid or obs.box is None:
            return False
        mx, my, mw = self._to_meas(obs.box)
        if not self.init:
            self.fx_.reset(mx); self.fy_.reset(my); self.fw_.reset(mw)
            self.t_state = self.t_last_obs = obs.t_capture
            self.init = True
            return True
        if obs.t_capture <= self.t_state:
            self.out_of_order += 1
            return False
        self._predict_to(obs.t_capture)
        # A width carried over from an earlier frame would say "not getting closer" and make the range late.
        parts = ((self.fx_, mx), (self.fy_, my), (self.fw_, mw))[:3 if obs.sized else 2]
        bad = False
        for f, z in parts:
            y, S = f.innovation(z)
            if abs(y) / math.sqrt(S) > self.gate:
                bad = True
        if bad:
            self.rejects += 1
            return False
        for f, z in parts:
            f.update(z)
        self.rejects = 0
        self.t_last_obs = obs.t_capture
        return True

    def estimate(self, t_now):
        if not self.init:
            return None
        # Predict a COPY forward so repeated reads do not advance the filter state.
        dt = max(0.0, t_now - self.t_state)
        px = self.fx_.x[0] + self.fx_.x[1] * dt
        py = self.fy_.x[0] + self.fy_.x[1] * dt
        pw = self.fw_.x[0] + self.fw_.x[1] * dt
        var = max(f.P[0, 0] + 2 * dt * f.P[0, 1] + dt * dt * f.P[1, 1] + f.q * dt ** 3 / 3 for f in (self.fx_, self.fy_))
        rng = self.rp.from_width(math.exp(pw))
        return StateEstimate(t_ref=t_now, t_last_obs=self.t_last_obs, x_n=px, y_n=py,
                             x_n_dot=self.fx_.x[1], y_n_dot=self.fy_.x[1],
                             log_w=pw, log_w_dot=self.fw_.x[1],
                             valid=self.rejects < self.max_rejects, rejects=self.rejects, range=rng,
                             sigma_n=math.sqrt(max(var, 0.0)))
