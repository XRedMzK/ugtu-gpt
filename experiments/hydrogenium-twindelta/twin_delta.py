"""Hydrogenium TwinDelta. Демонстрация одного шага одной головы в NumPy."""
import numpy as np


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def step(state, key, value, decay, logit, d=0.0, r=(0.0, 0.0)):
    """S имеет форму [K,V]. Входной ключ нормирован. d и r заданы извне."""
    state, key, value, r = (np.asarray(x, dtype=np.float64) for x in (state, key, value, r))
    if (state.shape != (key.size, value.size) or value.ndim != 1
            or key.ndim != 1 or value.size % 2 or r.shape != (2,)):
        raise ValueError("Нужны ключ [K], значение [V] чётной длины и два сдвига записи")
    if not (0 <= decay <= 1 and np.linalg.norm(key) <= 1 + 1e-12):
        raise ValueError("Проверьте норму ключа и коэффициент забывания")

    z = logit + np.array([d, -d])
    b = sigmoid(z)
    limit = np.log(16.0)
    gamma = limit * np.tanh(r / limit)
    scale = np.exp(gamma) / (1 + b * np.expm1(gamma))

    prior = (decay * state).reshape(key.size, 2, -1)
    old = np.einsum("i,ijv->jv", key, prior)
    residual = b[:, None] * (scale[:, None] * value.reshape(2, -1) - old)
    return (prior + key[:, None, None] * residual).reshape(state.shape)


def check():
    rng = np.random.default_rng(375)
    for _ in range(128):
        s, other = rng.normal(size=(2, 16, 32))
        k = rng.normal(size=16)
        k /= np.linalg.norm(k)
        v = rng.normal(size=32)
        alpha, ell = rng.random(), rng.normal()
        original = alpha * s + sigmoid(ell) * np.outer(k, v - k @ (alpha * s))
        np.testing.assert_allclose(step(s, k, v, alpha, ell), original, atol=1e-12, rtol=0)

        d, *r = rng.normal(size=3)
        active = step(s, k, v, alpha, ell, d, r)
        z = ell + np.array([d, -d])
        gamma = np.log(16) * np.tanh(np.array(r) / np.log(16))
        erase = sigmoid(z).repeat(16)
        write = sigmoid(z + gamma).repeat(16)
        direct = alpha * s + np.outer(k, write * v - erase * (k @ (alpha * s)))
        np.testing.assert_allclose(active, direct, atol=1e-12, rtol=0)
        diff = active - step(other, k, v, alpha, ell, d, r)
        assert np.linalg.norm(diff) <= alpha * np.linalg.norm(s - other) + 1e-12

    # Одинаковые столбцы, нулевое новое значение, стирание 10% и 90%.
    y = step([[1., 1.]], [1.], [0., 0.], 1., 0., d=-np.log(9))
    np.testing.assert_allclose(y, [[.9, .1]], atol=1e-12, rtol=0)
    print("128 проверок пройдено. После выборочного стирания", y[0])


if __name__ == "__main__":
    check()
