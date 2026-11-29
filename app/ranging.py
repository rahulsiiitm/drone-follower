"""Range provider. Only produces 'approximate' (known-size) or 'unavailable'.
'metric' is reserved for a validated sensor (stereo/other) and is never produced here."""
from .types import RangeResult


class KnownSizeRange:
    """Z ~= fx * L / w_px. Approximate: depends on leader attitude and box edge quality."""

    def __init__(self, fx, known_width_m=None, sigma_frac=0.3):
        self.fx = fx
        self.L = known_width_m
        self.sigma_frac = sigma_frac

    @property
    def available(self):
        return self.L is not None and self.L > 0

    def from_width(self, w_px):
        if not self.available or w_px is None or w_px <= 0:
            return RangeResult("unavailable", source="known_size")
        z = self.fx * self.L / w_px
        return RangeResult("approximate", z_m=z, sigma_m=z * self.sigma_frac, source="known_size")

    def desired_width_px(self, separation_m):
        if not self.available:
            return None
        return self.fx * self.L / separation_m
