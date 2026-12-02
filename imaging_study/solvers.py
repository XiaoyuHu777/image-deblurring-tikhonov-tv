"""Periodic image operators and two gradient-regularized inverse solvers."""

from dataclasses import dataclass

import numpy as np


def gradient(image):
    """Forward pixel differences in the horizontal and vertical directions."""
    return np.stack((np.roll(image, -1, axis=1) - image,
                     np.roll(image, -1, axis=0) - image))


def gradient_adjoint(field):
    horizontal, vertical = field
    return (np.roll(horizontal, 1, axis=1) - horizontal
            + np.roll(vertical, 1, axis=0) - vertical)


def gaussian(size=9, std=1.5):
    samples = np.arange(size) - size // 2
    weights = np.exp(-samples**2 / (2 * std**2))
    weights /= weights.sum()
    return weights[:, None] * weights[None, :]


def norm(values):
    return float(np.sqrt(np.sum(values**2)))


@dataclass(frozen=True)
class ADMM:
    rho: float = 0.03
    abs_tol: float = 1e-6
    rel_tol: float = 1e-3
    max_iterations: int = 5000
    adaptive: bool = True


@dataclass
class Reconstruction:
    image: np.ndarray
    converged: bool
    iterations: int
    history: list[dict]


class PeriodicBlur:
    """FFT symbols for circular convolution and the discrete Laplacian."""

    def __init__(self, shape, size=9, std=1.5):
        self.shape = tuple(shape)
        self.kernel = gaussian(size, std)
        rows, cols = self.shape
        positions = np.arange(size) - size // 2
        impulse = np.zeros(self.shape)
        np.add.at(impulse, (positions[:, None] % rows, positions[None, :] % cols),
                  self.kernel)
        self.h = np.fft.rfft2(impulse)
        self.h2 = np.abs(self.h)**2
        self.laplacian = (4 * np.sin(np.pi * np.fft.fftfreq(rows))[:, None]**2
                          + 4 * np.sin(np.pi * np.fft.rfftfreq(cols))[None, :]**2)

    def inverse_fft(self, spectrum):
        return np.fft.irfft2(spectrum, s=self.shape, axes=(0, 1))

    def forward(self, x):
        return self.inverse_fft(self.h * np.fft.rfft2(x))

    def adjoint(self, y):
        return self.inverse_fft(self.h.conj() * np.fft.rfft2(y))

    def tikhonov(self, y, weight):
        rhs = self.h.conj() * np.fft.rfft2(y)
        x = self.inverse_fft(rhs / (self.h2 + 2 * weight * self.laplacian))
        return Reconstruction(x, True, 1, [])

    def tv(self, y, weight, settings=ADMM(), *, trace=False):
        z = gradient(y)
        u = np.zeros_like(z)
        rho = settings.rho
        rhs = self.h.conj() * np.fft.rfft2(y)
        denominator = self.h2 + rho * self.laplacian
        history = []
        for step in range(1, settings.max_iterations + 1):
            xhat = (rhs + rho * np.fft.rfft2(gradient_adjoint(z - u))) / denominator
            x = self.inverse_fft(xhat)
            dx = gradient(x)
            shifted = dx + u
            new_z = np.sign(shifted) * np.maximum(np.abs(shifted) - weight / rho, 0)
            mismatch = dx - new_z
            u += mismatch

            primal = norm(mismatch)
            dual = rho * norm(gradient_adjoint(new_z - z))
            z = new_z
            primal_tol = np.sqrt(z.size) * settings.abs_tol + settings.rel_tol * max(norm(dx), norm(z))
            dual_tol = np.sqrt(x.size) * settings.abs_tol + settings.rel_tol * rho * norm(gradient_adjoint(u))

            if trace:
                discrepancy = self.inverse_fft(self.h * xhat) - y
                history.append({
                    "iteration": step, "rho": rho,
                    "objective": float(0.5 * np.sum(discrepancy**2) + weight * np.abs(dx).sum()),
                    "primal_ratio": float(primal / primal_tol),
                    "dual_ratio": float(dual / dual_tol),
                })
            if primal <= primal_tol and dual <= dual_tol:
                return Reconstruction(x, True, step, history)

            if settings.adaptive and step % 25 == 0 and step < settings.max_iterations:
                p, d = primal / primal_tol, dual / dual_tol
                new_rho = rho
                if p > 5 * d:
                    new_rho = min(1e3, 2 * rho)
                elif d > 5 * p:
                    new_rho = max(1e-6, rho / 2)
                if new_rho != rho:
                    u *= rho / new_rho
                    rho = new_rho
                    denominator = self.h2 + rho * self.laplacian

        return Reconstruction(x, False, settings.max_iterations, history)
