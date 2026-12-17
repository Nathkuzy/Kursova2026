"""
gradcheck.py — контрольний приклад: порівняння аналітичних градієнтів
з чисельними (центральна скінченна різниця). Відносна похибка має бути < 1e-5.
"""
import numpy as np
from dipole_nn import SpatialNet, grid_positions


def check(kind, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (5, 9))
    Y = np.eye(3)[rng.integers(0, 3, 5)]
    net = SpatialNet([9, 6, 3], grid_positions(3, 3), kind=kind, cutoff=1.6,
                     rep_lambda=1e-2, seed=seed)
    _, g = net.loss_and_grads(X, Y)
    h, rows = 1e-6, []
    for k, v in net.p.items():
        if k == 'P0':
            continue
        num = np.zeros_like(v)
        for idx in np.ndindex(v.shape):
            old = v[idx]
            v[idx] = old + h; lp, _ = net.loss_and_grads(X, Y)
            v[idx] = old - h; lm, _ = net.loss_and_grads(X, Y)
            v[idx] = old
            num[idx] = (lp - lm) / (2 * h)
        err = np.linalg.norm(num - g[k]) / max(np.linalg.norm(num) + np.linalg.norm(g[k]), 1e-12)
        rows.append((k, v.size, err))
    return rows


if __name__ == '__main__':
    for kind in ('dipole', 'isotropic'):
        print(f'Модель: {kind}')
        for k, n, e in check(kind):
            print(f'  {k:4s}  параметрів={n:3d}  відносна похибка={e:.2e}')
