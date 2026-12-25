import random
import numpy as np


class GaussianDegradation:
    """Synthetic additive white Gaussian noise generator for denoising training."""

    SIGMA_MAP = {0: 15, 1: 25, 2: 50}

    def _add_gaussian_noise(self, clean_patch: np.ndarray, sigma: float) -> np.ndarray:
        noise = np.random.randn(*clean_patch.shape)
        return np.clip(clean_patch + noise * sigma, 0, 255).astype(np.uint8)

    def single_degrade(self, clean_patch: np.ndarray, degrade_type: int = None) -> np.ndarray:
        if degrade_type is None:
            degrade_type = random.randint(0, 2)
        sigma = self.SIGMA_MAP[degrade_type]
        return self._add_gaussian_noise(clean_patch, sigma)
