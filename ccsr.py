"""CCSR v13 learner. Only in-memory support arrays, frozen text and a shared configuration."""
import numpy as np
from scipy.special import softmax
from scipy.linalg import cho_factor, cho_solve


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evidence(x, y, text):
    C = len(text)
    assert x.ndim == text.ndim == 2 and len(x) == len(y) and y.ndim == 1
    assert np.issubdtype(y.dtype, np.integer) and np.all((y >= 0) & (y < C))
    X, T = unit(x.astype(float)), unit(text.astype(float))
    Y = np.eye(C)[y]
    sums = Y.T @ X
    F = 100 * (X @ unit(T + unit(sums)).T)
    # Never include an image in its own class prototype.
    proto = sums[y] - X
    proto[Y.sum(0)[y] == 1] = 0
    F[np.arange(len(y)), y] = 100 * np.einsum('ij,ij->i', X, unit(T[y] + unit(proto)))
    base = X @ T.T
    V = softmax(100 * base, axis=1)
    A = Y.T @ V
    assert np.isfinite(F).all() and np.isfinite(A).all()
    return X, T, Y, F, A, base


def system(A, independent=False):
    u, v = A.sum(1), A.sum(0)
    h = (u + v) / 2
    if independent:
        A = np.outer(u, v) / A.sum()
    W = A + A.T
    np.fill_diagonal(W, 0)
    return h, W


def derivatives(b, logits, h, W, gamma, beta, jacobian=True):
    Q = softmax(logits + b, axis=1)
    m = Q.sum(0)
    D = np.tanh((beta / 2) * (m[:, None] - m[None, :]))
    g = m - h + (W * D).sum(1) / 2
    err = b + gamma * g
    if not jacobian:
        return err
    edge = (beta / 4) * W * (1 - D * D)
    H = np.diag(1 + edge.sum(1)) - edge
    S = np.diag(m) - Q.T @ Q
    return Q, err, np.eye(len(m)) + gamma * (H @ S)


def correct(logits, h, W, gamma, beta):
    assert gamma >= 0 and beta >= 0
    b = np.zeros_like(h)
    for step in range(101):
        Q, err, J = derivatives(b, logits, h, W, gamma, beta)
        residual = np.max(np.abs(err))
        if residual <= 1e-8:
            assert np.isfinite(Q).all() and np.all(Q >= 0)
            assert np.max(np.abs(Q.sum(1) - 1)) < 1e-12
            return Q, b, step, float(residual)
        delta = np.linalg.solve(J, err)
        slope = err @ err
        for k in range(45):
            t = 2. ** (-k)
            candidate = b - t * delta
            z = derivatives(candidate, logits, h, W, gamma, beta, False)
            if z @ z <= (1 - 2e-4 * t) * slope:
                b = candidate
                break
        else:
            raise ArithmeticError("backtracking failed")
    raise ArithmeticError("stationarity not attained")


def prepare(x, y, text):
    X, T, Y, F, A, base = evidence(x, y, text)
    kernel = np.exp(-1.75 * (1 - X @ X.T))
    factor = cho_factor(np.eye(len(X)) + 2 * kernel, lower=True)
    return X, T, Y, F, A, base, factor


def fit(state, params, independent=False):
    X, T, Y, F, A, base, factor = state
    lam, tau, gamma, beta = params
    assert tau > 0 and lam >= 0
    Q, b, steps, err = correct(F / tau + lam * Y, *system(A, independent), gamma, beta)
    B = cho_solve(factor, Q - base)
    return Q, B, b, steps, err


def project(state, query):
    X, T = state[:2]
    q = unit(query.astype(float))
    return q @ T.T, np.exp(-1.75 * (1 - q @ X.T))


def predict(projection, B):
    raw, sim = projection
    scores = raw + sim @ B
    assert np.isfinite(scores).all()
    return np.argmax(scores, axis=1).astype('int16')
