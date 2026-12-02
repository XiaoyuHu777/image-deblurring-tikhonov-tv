"""Verify operators and solutions against independent spatial references."""

import json

import numpy as np
from scipy.ndimage import convolve
from scipy.optimize import LinearConstraint, minimize

from .solvers import ADMM, PeriodicBlur, gradient, gradient_adjoint, norm


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def relative_error(actual, expected):
    return norm(np.asarray(actual) - expected) / norm(np.asarray(expected))


def direct_blur(x):
    axis = np.arange(-4, 5)
    weights = np.exp(-(axis[:, None]**2 + axis[None, :]**2) / (2 * 1.5**2))
    return convolve(x, weights / weights.sum(), mode="wrap")


def reference_problem(y, weight):
    h, w = y.shape
    n = y.size
    design = np.column_stack([direct_blur(e.reshape(y.shape)).ravel() for e in np.eye(n)])
    coords = np.arange(n).reshape(y.shape)
    rows = np.arange(n)
    differences = np.zeros((2 * n, n))
    differences[rows, rows] = -1
    differences[rows, np.roll(coords, -1, axis=1).ravel()] = 1
    differences[n + rows, rows] = -1
    differences[n + rows, np.roll(coords, -1, axis=0).ravel()] = 1

    identity = np.eye(2 * n)
    gl = np.vstack([np.hstack([-differences, identity]), np.hstack([differences, identity])])
    target = y.ravel()

    def loss(v):
        error = np.einsum("ij,j->i", design, v[:n]) - target
        return 0.5 * np.sum(error**2) + weight * v[n:].sum()

    def jac(v):
        error = np.einsum("ij,j->i", design, v[:n]) - target
        return np.r_[np.einsum("ij,i->j", design, error), np.full(2 * n, weight)]

    initial = np.r_[target, np.abs(np.einsum("ij,j->i", differences, target)) + 0.01]
    optimum = minimize(loss, initial, jac=jac, method="SLSQP",
                       constraints=[LinearConstraint(gl, 0, np.inf)],
                       options={"ftol": 1e-13, "maxiter": 1000})
    require(optimum.success and np.min(np.einsum("ij,j->i", gl, optimum.x)) >= -1e-9,
            f"Reference problem failed for {h} by {w}: {optimum.message}")
    return optimum.x[:n].reshape(y.shape), optimum.fun


def run_checks():
    rng = np.random.default_rng(658)
    x = rng.uniform(size=(9, 14))
    y = rng.uniform(size=x.shape)
    field = rng.normal(size=(2, *x.shape))
    forward = PeriodicBlur(x.shape)
    weight = 0.02
    tk = forward.tikhonov(y, weight).image
    expected = forward.adjoint(y)
    normal = forward.adjoint(forward.forward(tk)) + 2 * weight * gradient_adjoint(gradient(tk))
    checks = {
        "fft_vs_direct": relative_error(forward.forward(x), direct_blur(x)),
        "blur_adjoint": relative_error(np.vdot(forward.forward(x), y), np.vdot(x, expected)),
        "gradient_adjoint": relative_error(np.vdot(gradient(x), field), np.vdot(x, gradient_adjoint(field))),
        "tikhonov_normal_residual": relative_error(normal, expected),
    }
    require(max(checks.values()) < 1e-12, f"Linear check failed: {checks}")

    phantom = np.zeros((6, 6))
    phantom[1:4, 2:5] = 0.75
    phantom[4:, :] = 0.15
    y = direct_blur(phantom) + rng.normal(0, 0.01, phantom.shape)
    weight = 0.004
    reference, objective = reference_problem(y, weight)
    model = PeriodicBlur(y.shape)
    for mode in ("fixed", "adaptive"):
        settings = ADMM(abs_tol=1e-11, rel_tol=1e-9, adaptive=(mode == "adaptive"))
        run = model.tv(y, weight, settings, trace=True)
        error = relative_error(run.image, reference)
        gap = abs(run.history[-1]["objective"] - objective)
        require(run.converged and error < 1e-5 and gap < 1e-8,
                f"TV {mode} check failed: error={error}, gap={gap}")
        checks[f"tv_{mode}"] = {"relative_image_error": error, "objective_gap": gap,
                                "iterations": run.iterations}
    return checks


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2))
