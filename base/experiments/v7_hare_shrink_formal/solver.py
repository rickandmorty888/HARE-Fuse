from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def clip_probability(values: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float64), epsilon, 1.0 - epsilon)


def logit(values: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    p = clip_probability(values, epsilon)
    return np.log(p / (1.0 - p))


def sigmoid(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    result = np.empty_like(x)
    positive = x >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exponential = np.exp(x[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def relative_features(anchor: np.ndarray, auxiliary: np.ndarray, epsilon: float = 1e-5):
    pa = clip_probability(anchor, epsilon)
    pm = clip_probability(auxiliary, epsilon)
    la = logit(pa, epsilon)
    lm = logit(pm, epsilon)
    delta = lm - la
    ua = pa * (1.0 - pa)
    um = pm * (1.0 - pm)
    return np.column_stack(
        (delta, np.abs(delta), la * delta, ua * delta, um * delta, um - ua)
    )


def fit_rms_scale(matrix: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    return np.sqrt(np.mean(np.square(np.asarray(matrix, dtype=np.float64)), axis=0)) + epsilon


def binary_nll(labels: np.ndarray, probability: np.ndarray, epsilon: float = 1e-5) -> float:
    y = np.asarray(labels, dtype=np.float64)
    p = clip_probability(probability, epsilon)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def bernoulli_kl(anchor: np.ndarray, fused: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    pa = clip_probability(anchor, epsilon)
    pf = clip_probability(fused, epsilon)
    return pa * np.log(pa / pf) + (1.0 - pa) * np.log((1.0 - pa) / (1.0 - pf))


def smooth_objective(labels, anchor, design, beta, tau, epsilon=1e-5):
    fused = sigmoid(logit(anchor, epsilon) + design @ beta)
    return binary_nll(labels, fused, epsilon) + float(tau) * float(
        np.mean(bernoulli_kl(anchor, fused, epsilon))
    )


def smooth_gradient(labels, anchor, design, beta, tau, epsilon=1e-5):
    y = np.asarray(labels, dtype=np.float64)
    pa = clip_probability(anchor, epsilon)
    pf = sigmoid(logit(pa, epsilon) + design @ beta)
    # BCE + tau KL(anchor || fused) has this exact logit gradient.
    return design.T @ ((1.0 + float(tau)) * pf - y - float(tau) * pa) / len(y)


def group_penalty(beta: np.ndarray, groups: list[np.ndarray]) -> float:
    return float(sum(np.sqrt(len(group)) * np.linalg.norm(beta[group]) for group in groups))


def prox_group(value: np.ndarray, step: float, penalty: float, groups: list[np.ndarray]):
    result = np.asarray(value, dtype=np.float64).copy()
    for group in groups:
        norm = float(np.linalg.norm(result[group]))
        threshold = float(step) * float(penalty) * np.sqrt(len(group))
        result[group] = 0.0 if norm <= threshold else result[group] * (1.0 - threshold / norm)
    return result


def lambda_max(labels, anchor, design, groups, tau, epsilon=1e-5) -> float:
    gradient = smooth_gradient(
        labels, anchor, design, np.zeros(design.shape[1], dtype=np.float64), tau, epsilon
    )
    return float(max(np.linalg.norm(gradient[group]) / np.sqrt(len(group)) for group in groups))


@dataclass
class SolverResult:
    beta: np.ndarray
    converged: bool
    iterations: int
    objective: float
    smooth_objective: float
    group_penalty: float
    step: float
    lambda_max: float
    active_groups: int
    convergence_reason: str
    final_objective_change: float
    final_parameter_change: float
    final_gradient_max_abs: float


def fit_group_residual(
    labels,
    anchor,
    design,
    groups,
    tau,
    lambda_ratio,
    max_iter=10000,
    objective_tolerance=1e-10,
    parameter_tolerance=1e-10,
    initial_step=1.0,
    epsilon=1e-5,
) -> SolverResult:
    labels = np.asarray(labels, dtype=int)
    anchor = clip_probability(anchor, epsilon)
    design = np.asarray(design, dtype=np.float64)
    beta = np.zeros(design.shape[1], dtype=np.float64)
    extrapolated = beta.copy()
    momentum = 1.0
    maximum = lambda_max(labels, anchor, design, groups, tau, epsilon)
    penalty = float(lambda_ratio) * maximum
    previous = smooth_objective(labels, anchor, design, beta, tau, epsilon)
    step = float(initial_step)
    converged = False
    convergence_reason = "max_iter"
    for iteration in range(1, int(max_iter) + 1):
        gradient = smooth_gradient(labels, anchor, design, extrapolated, tau, epsilon)
        local_step = step
        smooth_before = smooth_objective(labels, anchor, design, extrapolated, tau, epsilon)
        while True:
            candidate = prox_group(extrapolated - local_step * gradient, local_step, penalty, groups)
            difference = candidate - extrapolated
            smooth_after = smooth_objective(labels, anchor, design, candidate, tau, epsilon)
            quadratic = smooth_before + float(gradient @ difference) + float(
                difference @ difference
            ) / (2.0 * local_step)
            if smooth_after <= quadratic + 1e-14 or local_step <= 1e-12:
                break
            local_step *= 0.5
        objective = smooth_after + penalty * group_penalty(candidate, groups)
        if objective > previous + 1e-14:
            # Monotone restart avoids oscillation while retaining FISTA speed.
            extrapolated = beta.copy()
            momentum = 1.0
            gradient = smooth_gradient(labels, anchor, design, extrapolated, tau, epsilon)
            local_step = step
            smooth_before = smooth_objective(labels, anchor, design, extrapolated, tau, epsilon)
            while True:
                candidate = prox_group(extrapolated - local_step * gradient, local_step, penalty, groups)
                difference = candidate - extrapolated
                smooth_after = smooth_objective(labels, anchor, design, candidate, tau, epsilon)
                quadratic = smooth_before + float(gradient @ difference) + float(
                    difference @ difference
                ) / (2.0 * local_step)
                if smooth_after <= quadratic + 1e-14 or local_step <= 1e-12:
                    break
                local_step *= 0.5
            objective = smooth_after + penalty * group_penalty(candidate, groups)
        parameter_change = float(np.max(np.abs(candidate - beta)))
        objective_change = abs(previous - objective)
        next_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum))
        next_extrapolated = candidate + ((momentum - 1.0) / next_momentum) * (candidate - beta)
        beta = candidate
        extrapolated = next_extrapolated
        momentum = next_momentum
        previous = objective
        step = min(local_step * 1.1, float(initial_step))
        if objective_change <= objective_tolerance:
            converged = True
            convergence_reason = "objective_tolerance"
            break
        if parameter_change <= parameter_tolerance:
            converged = True
            convergence_reason = "parameter_tolerance"
            break
    active = sum(float(np.linalg.norm(beta[group])) > 1e-12 for group in groups)
    final_gradient = smooth_gradient(labels, anchor, design, beta, tau, epsilon)
    return SolverResult(
        beta=beta,
        converged=converged,
        iterations=iteration,
        objective=float(previous),
        smooth_objective=float(smooth_objective(labels, anchor, design, beta, tau, epsilon)),
        group_penalty=float(group_penalty(beta, groups)),
        step=float(step),
        lambda_max=float(maximum),
        active_groups=int(active),
        convergence_reason=convergence_reason,
        final_objective_change=float(objective_change),
        final_parameter_change=float(parameter_change),
        final_gradient_max_abs=float(np.max(np.abs(final_gradient))),
    )


def soft_target_gradient_audit(labels, anchor, design, beta, tau, epsilon=1e-5) -> float:
    direct = smooth_gradient(labels, anchor, design, beta, tau, epsilon)
    target = (np.asarray(labels, float) + float(tau) * clip_probability(anchor, epsilon)) / (
        1.0 + float(tau)
    )
    probability = sigmoid(logit(anchor, epsilon) + design @ beta)
    equivalent = (1.0 + float(tau)) * design.T @ (probability - target) / len(target)
    return float(np.max(np.abs(direct - equivalent)))
