import math
from collections import deque

import numpy as np
from scipy import signal


class DTAwareEMA:
    def __init__(self, tau=0.5):
        self.tau = max(float(tau), 1e-3)
        self.y = None
        self.t_prev = None

    def reset(self):
        self.y = None
        self.t_prev = None

    def update(self, x, t):
        x = float(x)
        t = float(t)
        if self.y is None or self.t_prev is None:
            self.y = x
        else:
            dt = max(t - self.t_prev, 1e-3)
            a = math.exp(-dt / self.tau)
            self.y = a * self.y + (1.0 - a) * x
        self.t_prev = t
        return self.y


class TimeWindowMovingAverage:
    def __init__(self, window_s=2.0):
        self.window_s = max(float(window_s), 1e-3)
        self.samples = deque()

    def reset(self):
        self.samples.clear()

    def update(self, x, t):
        t = float(t)
        self.samples.append((t, float(x)))
        cutoff = t - self.window_s
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        if not self.samples:
            return float(x)
        return sum(v for _, v in self.samples) / len(self.samples)


class MedianFilter:
    def __init__(self, window_size=5):
        window_size = max(3, int(window_size) | 1)
        self.samples = deque(maxlen=window_size)

    def reset(self):
        self.samples.clear()

    def update(self, x, t):
        self.samples.append(float(x))
        return float(np.median(np.fromiter(self.samples, dtype=float)))


class HampelFilter:
    def __init__(self, window_size=7, n_sigma=3.0):
        window_size = max(3, int(window_size) | 1)
        self.samples = deque(maxlen=window_size)
        self.n_sigma = max(float(n_sigma), 0.0)

    def reset(self):
        self.samples.clear()

    def update(self, x, t):
        x = float(x)
        self.samples.append(x)
        if len(self.samples) < 3:
            return x
        values = np.fromiter(self.samples, dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad <= 1e-9:
            return x
        limit = self.n_sigma * 1.4826 * mad
        return float(np.clip(x, median - limit, median + limit))


class CausalFIR:
    def __init__(self, b):
        self.b = np.asarray(b, dtype=float)
        self.a = np.array([1.0])
        self._reset_state()

    def _reset_state(self):
        self.zi = np.zeros(max(len(self.b), len(self.a)) - 1)

    def reset(self):
        self._reset_state()

    def update(self, x, t):
        y, self.zi = signal.lfilter(self.b, self.a, [float(x)], zi=self.zi)
        return float(y[0])


class CausalButterworth:
    def __init__(self, cutoff_hz=1.0, fs=20.0, order=2):
        fs = max(float(fs), 1e-3)
        cutoff_hz = min(max(float(cutoff_hz), 1e-3), fs * 0.49)
        self.b, self.a = signal.butter(int(order), cutoff_hz, btype="low", fs=fs)
        self._reset_state()

    def _reset_state(self):
        self.zi = np.zeros(max(len(self.b), len(self.a)) - 1)

    def reset(self):
        self._reset_state()

    def update(self, x, t):
        y, self.zi = signal.lfilter(self.b, self.a, [float(x)], zi=self.zi)
        return float(y[0])


class CascadeFilter:
    def __init__(self, filters):
        self.filters = [f for f in filters if f is not None]

    def reset(self):
        for f in self.filters:
            f.reset()

    def update(self, x, t):
        for f in self.filters:
            x = f.update(x, t)
        return x


def build_online_filter(kind="ema", tau=0.5, window_s=2.0, fs=20.0,
                        cutoff_hz=1.0, order=2, hampel_window=7,
                        hampel_sigma=3.0):
    kind = (kind or "ema").lower()
    if kind in ("none", "off", "raw"):
        return None
    if kind in ("ma", "moving_average", "mean"):
        return TimeWindowMovingAverage(window_s=window_s)
    if kind in ("median", "med"):
        return MedianFilter(window_size=5)
    if kind == "hampel":
        return HampelFilter(window_size=hampel_window, n_sigma=hampel_sigma)
    if kind in ("fir", "fir_hamming", "hamming"):
        fs = max(float(fs), 1e-3)
        cutoff_hz = min(max(float(cutoff_hz), 1e-3), fs * 0.49)
        b = signal.firwin(21, cutoff_hz, window="hamming", fs=fs)
        return CausalFIR(b)
    if kind in ("butter", "butterworth", "iir"):
        return CausalButterworth(cutoff_hz=cutoff_hz, fs=fs, order=order)
    if kind == "hampel_ema":
        return CascadeFilter([
            HampelFilter(window_size=hampel_window, n_sigma=hampel_sigma),
            DTAwareEMA(tau=tau),
        ])
    if kind == "hampel_ma":
        return CascadeFilter([
            HampelFilter(window_size=hampel_window, n_sigma=hampel_sigma),
            TimeWindowMovingAverage(window_s=window_s),
        ])
    return DTAwareEMA(tau=tau)
