"""
dipole_nn.py — нейронна мережа з анізотропною дипольною взаємодією
та градієнтною оптимізацією просторових координат нейронів.

Кожен нейрон має координати r ∈ R^3 і дипольний момент m ∈ R^3.
Вага синаптичного зв'язку між нейроном i шару l та нейроном j шару l+1
дорівнює (зі знаком «мінус») енергії диполь-дипольної взаємодії:

    w_ij = [ (m_i·m_j) − 3 (m_i·r_ij)(m_j·r_ij) / ρ_ij² ] / ρ_ij³,
    r_ij = r_j − r_i,  ρ_ij = sqrt(|r_ij|² + ε²),

помножена на гладку функцію обрізання f(ρ) = ½(1 + cos(πρ/R)):
зв'язок існує лише при ρ_ij < R (розріджені дипольні зв'язки).
Усі градієнти (за координатами, моментами та зсувами) обчислюються
аналітично; їх правильність перевіряє gradcheck.py.

Залежності: лише NumPy.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Гладка функція обрізання f(ρ) = ½(1 + cos(πρ/R)) при ρ < R, інакше 0
# ---------------------------------------------------------------------------
def cutoff_fn(rho, R):
    """Повертає f(ρ) та f'(ρ)/ρ (для ланцюгового правила по r)."""
    if not R:
        return np.ones_like(rho), np.zeros_like(rho)
    inside = rho < R
    f = np.where(inside, 0.5 * (1 + np.cos(np.pi * rho / R)), 0.0)
    df = np.where(inside, -0.5 * np.pi / R * np.sin(np.pi * rho / R), 0.0)
    return f, df / rho


# ---------------------------------------------------------------------------
# Парні взаємодії між двома шарами нейронів
# ---------------------------------------------------------------------------
class DipoleInteraction:
    """Анізотропна диполь-дипольна взаємодія (моменти — вектори R^3)."""
    moment_dim = 3

    def __init__(self, eps=0.1, cutoff=None):
        self.eps, self.cutoff = eps, cutoff

    def forward(self, Pa, Ma, Pb, Mb):
        r = Pb[None, :, :] - Pa[:, None, :]                  # (na, nb, 3)
        rho2 = (r ** 2).sum(-1) + self.eps ** 2
        rho = np.sqrt(rho2)
        f, dfr = cutoff_fn(rho, self.cutoff)
        inv3 = rho ** -3
        inv5 = inv3 / rho2
        a = Ma @ Mb.T                                       # m_i·m_j
        p = np.einsum('ik,ijk->ij', Ma, r)                  # m_i·r_ij
        q = np.einsum('jk,ijk->ij', Mb, r)                  # m_j·r_ij
        U = a * inv3 - 3.0 * p * q * inv5                   # дипольний множник
        W = U * f
        self.cache = (r, rho2, inv3, inv5, f, a, p, q, Ma, Mb, U, dfr)
        return W

    def backward(self, G):
        """G = ∂L/∂W  ->  (∂L/∂Pa, ∂L/∂Ma, ∂L/∂Pb, ∂L/∂Mb)."""
        r, rho2, inv3, inv5, f, a, p, q, Ma, Mb, U, dfr = self.cache
        Gm = G * f
        inv7 = inv5 / rho2
        # ∂w/∂m_i = m_j/ρ³ − 3 q r/ρ⁵ ;  ∂w/∂m_j = m_i/ρ³ − 3 p r/ρ⁵
        dMa = (Gm * inv3) @ Mb - 3.0 * np.einsum('ij,ijk->ik', Gm * q * inv5, r)
        dMb = (Gm * inv3).T @ Ma - 3.0 * np.einsum('ij,ijk->jk', Gm * p * inv5, r)
        # ∂w/∂r = (−3a/ρ⁵ + 15pq/ρ⁷) r − 3 (q m_i + p m_j)/ρ⁵
        coef = (-3.0 * a * inv5 + 15.0 * p * q * inv7) * Gm
        dr = coef[..., None] * r
        dr -= 3.0 * (Gm * inv5 * q)[..., None] * Ma[:, None, :]
        dr -= 3.0 * (Gm * inv5 * p)[..., None] * Mb[None, :, :]
        dr += (G * U * dfr)[..., None] * r                  # внесок функції обрізання
        dPb = dr.sum(0)
        dPa = -dr.sum(1)
        return dPa, dMa, dPb, dMb


class IsotropicInteraction:
    """Ізотропна взаємодія «зарядів» w_ij = q_i q_j / ρ³ (базова модель)."""
    moment_dim = 1

    def __init__(self, eps=0.1, cutoff=None):
        self.eps, self.cutoff = eps, cutoff

    def forward(self, Pa, Qa, Pb, Qb):
        r = Pb[None, :, :] - Pa[:, None, :]
        rho2 = (r ** 2).sum(-1) + self.eps ** 2
        rho = np.sqrt(rho2)
        f, dfr = cutoff_fn(rho, self.cutoff)
        inv3 = rho ** -3
        qq = Qa[:, 0][:, None] * Qb[:, 0][None, :]
        W = qq * inv3 * f
        self.cache = (r, rho2, inv3, f, qq, Qa, Qb, dfr)
        return W

    def backward(self, G):
        r, rho2, inv3, f, qq, Qa, Qb, dfr = self.cache
        Gm = G * f
        dQa = ((Gm * inv3) @ Qb[:, 0])[:, None]
        dQb = ((Gm * inv3).T @ Qa[:, 0])[:, None]
        dr = (-3.0 * qq * inv3 / rho2 * Gm + G * qq * inv3 * dfr)[..., None] * r
        return -dr.sum(1), dQa, dr.sum(0), dQb


# ---------------------------------------------------------------------------
# Мережа
# ---------------------------------------------------------------------------
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class SpatialNet:
    """Багатошарова мережа, ваги якої визначаються просторовою взаємодією.

    sizes      — кількість нейронів у шарах, напр. [64, 48, 10]
    input_pos  — фіксовані координати вхідних нейронів (n0, 3)
    kind       — 'dipole' або 'isotropic'
    cutoff     — радіус обрізання R (число, None або список для кожної пари шарів)
    """

    def __init__(self, sizes, input_pos, kind='dipole', eps=0.1, cutoff=None,
                 layer_gap=0.5, spread=1.0, m_scale=0.35, rep_lambda=1e-3,
                 rep_sigma=0.15, seed=0):
        rng = np.random.default_rng(seed)
        Inter = DipoleInteraction if kind == 'dipole' else IsotropicInteraction
        self.kind, self.sizes = kind, sizes
        cuts = cutoff if isinstance(cutoff, (list, tuple)) else [cutoff] * (len(sizes) - 1)
        self.inter = [Inter(eps, c) for c in cuts]
        d = Inter.moment_dim
        self.p = {}
        for l, n in enumerate(sizes):
            if l == 0:
                self.p['P0'] = np.asarray(input_pos, float).copy()
            else:
                P = np.empty((n, 3))
                P[:, :2] = rng.uniform(-spread, spread, (n, 2))
                P[:, 2] = layer_gap * l + rng.normal(0, 0.02, n)
                self.p[f'P{l}'] = P
                self.p[f'b{l}'] = np.zeros(n)
            self.p[f'M{l}'] = rng.normal(0, m_scale, (n, d))
        self.rep_lambda, self.rep_sigma = rep_lambda, rep_sigma
        self.trainable_pos = True

    # кількість параметрів, що навчаються
    def n_params(self):
        keys = [k for k in self.p if k != 'P0']
        if not self.trainable_pos:
            keys = [k for k in keys if not k.startswith('P')]
        return int(sum(self.p[k].size for k in keys))

    def weights(self):
        L = len(self.sizes)
        return [self.inter[l].forward(self.p[f'P{l}'], self.p[f'M{l}'],
                                      self.p[f'P{l+1}'], self.p[f'M{l+1}'])
                for l in range(L - 1)]

    def forward(self, X):
        self.Ws = self.weights()
        self.acts = [X]
        h = X
        for l, W in enumerate(self.Ws):
            z = h @ W + self.p[f'b{l+1}']
            h = np.tanh(z) if l < len(self.Ws) - 1 else softmax(z)
            self.acts.append(h)
        return h

    def loss_and_grads(self, X, Y):
        """Крос-ентропія + потенціал відштовхування нейронів; Y — one-hot."""
        n = len(X)
        out = self.forward(X)
        loss = -np.sum(Y * np.log(out + 1e-12)) / n
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        delta = (out - Y) / n                                    # ∂L/∂z вихідного шару
        for l in reversed(range(len(self.Ws))):
            h_prev = self.acts[l]
            G = h_prev.T @ delta                                 # ∂L/∂W_l
            g[f'b{l+1}'] += delta.sum(0)
            dPa, dMa, dPb, dMb = self.inter[l].backward(G)
            g[f'P{l}'] += dPa; g[f'M{l}'] += dMa
            g[f'P{l+1}'] += dPb; g[f'M{l+1}'] += dMb
            if l > 0:
                delta = (delta @ self.Ws[l].T) * (1 - h_prev ** 2)
        # потенціал відштовхування всередині кожного шару (крім вхідного)
        lam, s2 = self.rep_lambda, self.rep_sigma ** 2
        if lam > 0:
            for l in range(1, len(self.sizes)):
                P = self.p[f'P{l}']
                D = P[:, None, :] - P[None, :, :]
                E = np.exp(-(D ** 2).sum(-1) / s2)
                np.fill_diagonal(E, 0.0)
                loss += lam * E.sum() / 2
                g[f'P{l}'] += lam * np.einsum('ij,ijk->ik', E, D) * (-2.0 / s2)
        g['P0'][:] = 0.0                                          # вхідні нейрони нерухомі
        if not self.trainable_pos:
            for k in g:
                if k.startswith('P'):
                    g[k][:] = 0.0
        return loss, g

    def predict(self, X):
        return self.forward(X).argmax(1)

    def sparsity(self):
        """Частка наявних зв'язків (ρ < R) серед усіх можливих."""
        Ws = self.weights()
        return sum((W != 0).sum() for W in Ws) / sum(W.size for W in Ws)


class MLP:
    """Класичний багатошаровий персептрон для порівняння."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.p = {}
        for l in range(len(sizes) - 1):
            self.p[f'W{l}'] = rng.normal(0, 1 / np.sqrt(sizes[l]), (sizes[l], sizes[l+1]))
            self.p[f'b{l+1}'] = np.zeros(sizes[l+1])

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def forward(self, X):
        self.acts = [X]
        h = X
        L = len(self.sizes) - 1
        for l in range(L):
            z = h @ self.p[f'W{l}'] + self.p[f'b{l+1}']
            h = np.tanh(z) if l < L - 1 else softmax(z)
            self.acts.append(h)
        return h

    def loss_and_grads(self, X, Y):
        n = len(X)
        out = self.forward(X)
        loss = -np.sum(Y * np.log(out + 1e-12)) / n
        g = {}
        delta = (out - Y) / n
        for l in reversed(range(len(self.sizes) - 1)):
            g[f'W{l}'] = self.acts[l].T @ delta
            g[f'b{l+1}'] = delta.sum(0)
            if l > 0:
                delta = (delta @ self.p[f'W{l}'].T) * (1 - self.acts[l] ** 2)
        return loss, g

    def predict(self, X):
        return self.forward(X).argmax(1)


# ---------------------------------------------------------------------------
# Оптимізатор Adam з окремими швидкостями навчання для груп параметрів
# ---------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        """lr — число або функція key -> learning rate."""
        self.lr = lr if callable(lr) else (lambda k: lr)
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.b1, self.b2, self.eps, self.t = b1, b2, eps, 0
        self.scale = 1.0                     # множник розкладу швидкості навчання

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.scale * self.lr(k) * mh / (np.sqrt(vh) + self.eps)


def lr_groups(lr_pos, lr_mom, lr_bias):
    def f(k):
        return {'P': lr_pos, 'M': lr_mom}.get(k[0], lr_bias)
    return f


def train(model, Xtr, Ytr, Xte, yte, epochs=60, batch=32, lr=None, seed=0, log=None):
    """Навчання міні-пакетами; повертає історію втрат і точності."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.p, lr if lr is not None else 0.01)
    hist = {'loss': [], 'train_acc': [], 'test_acc': []}
    ytr = Ytr.argmax(1)
    for ep in range(epochs):
        opt.scale = 0.5 * (1 + np.cos(np.pi * ep / epochs))   # косинусний розклад
        idx = rng.permutation(len(Xtr))
        losses = []
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            loss, g = model.loss_and_grads(Xtr[b], Ytr[b])
            opt.step(model.p, g)
            losses.append(loss)
        hist['loss'].append(float(np.mean(losses)))
        hist['train_acc'].append(float((model.predict(Xtr) == ytr).mean()))
        hist['test_acc'].append(float((model.predict(Xte) == yte).mean()))
        if log and (ep % log == 0 or ep == epochs - 1):
            print(f'  епоха {ep:3d}  loss={hist["loss"][-1]:.4f}  '
                  f'train={hist["train_acc"][-1]:.3f}  test={hist["test_acc"][-1]:.3f}')
    return hist


def grid_positions(h, w, z=0.0, extent=1.0):
    """Координати пікселів зображення h×w на площині z (вхідний шар)."""
    ys, xs = np.meshgrid(np.linspace(extent, -extent, h), np.linspace(-extent, extent, w),
                         indexing='ij')
    return np.stack([xs.ravel(), ys.ravel(), np.full(h * w, z)], 1)
