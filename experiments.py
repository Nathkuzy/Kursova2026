"""
experiments.py — усі обчислювальні експерименти курсової роботи.

Запуск:  python experiments.py
Результати: results/results.json та рисунки results/fig_*.png
"""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from dipole_nn import SpatialNet, MLP, train, lr_groups, grid_positions
from gradcheck import check

OUT = 'results'
os.makedirs(OUT, exist_ok=True)
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']   # категоріальна палітра
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
R = {}
EPOCHS, SEEDS = 80, [0, 1, 2, 3, 4]

# ---------------------------------------------------------------- дані
d = load_digits()
X, y = d.data / 16.0, d.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
Ytr = np.eye(10)[ytr]
P0 = grid_positions(8, 8)
R['data'] = {'n_total': len(X), 'n_train': len(Xtr), 'n_test': len(Xte)}

# ---------------------------------------------------------------- 1. перевірка градієнтів
print('1. Перевірка градієнтів')
R['gradcheck'] = {k: [(n, p, float(e)) for n, p, e in check(k)] for k in ('dipole', 'isotropic')}
print('   max похибка:', max(e for v in R['gradcheck'].values() for _, _, e in v))

# ---------------------------------------------------------------- 2. контрольний приклад «два півмісяці»
print('2. Контрольний приклад: два півмісяці')
Xm, ym = make_moons(400, noise=0.15, random_state=0)
Xm = (Xm - Xm.mean(0)) / Xm.std(0)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.25, random_state=0)
Pin = np.array([[-0.5, 0, 0], [0.5, 0, 0]])
moons = {}
for name, tp in (('fixed', False), ('trainable', True)):
    net = SpatialNet([2, 16, 2], Pin, kind='dipole', cutoff=None, spread=0.8, seed=3)
    net.trainable_pos = tp
    P_before = net.p['P1'].copy()
    h = train(net, Xm_tr, np.eye(2)[ym_tr], Xm_te, ym_te, epochs=150, batch=32,
              lr=lr_groups(0.02 if tp else 0.0, 0.02, 0.02), seed=0)
    moons[name] = (net, P_before, h)
    R[f'moons_{name}'] = {'test_acc': h['test_acc'][-1], 'train_acc': h['train_acc'][-1],
                          'final_loss': h['loss'][-1]}
    print(f'   {name}: test={h["test_acc"][-1]:.3f}')

fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 250), np.linspace(-2.5, 2.5, 250))
for ax, (name, title) in zip(axs[:2], (('fixed', 'а) координати фіксовані'),
                                        ('trainable', 'б) координати оптимізуються'))):
    net = moons[name][0]
    Z = net.forward(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    ax.contourf(gx, gy, Z, levels=20, cmap='RdBu_r', alpha=0.35, vmin=0, vmax=1)
    ax.contour(gx, gy, Z, levels=[0.5], colors='#333333', linewidths=1.2)
    for c, col in ((0, C[0]), (1, C[1])):
        ax.scatter(*Xm[ym == c].T, s=10, color=col, edgecolor='white', linewidth=0.4)
    ax.set_title(f'{title}\nточність на тесті {R["moons_" + name]["test_acc"]*100:.1f} %')
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax = axs[2]
net, Pb, _ = moons['trainable']
ax.scatter(Pb[:, 0], Pb[:, 1], s=30, facecolor='white', edgecolor=C[0], label='до навчання')
ax.scatter(net.p['P1'][:, 0], net.p['P1'][:, 1], s=30, color=C[0], label='після навчання')
for a, b in zip(Pb, net.p['P1']):
    ax.annotate('', b[:2], a[:2], arrowprops=dict(arrowstyle='->', color='#9c9c9c', lw=0.7))
ax.scatter(Pin[:, 0], Pin[:, 1], marker='s', s=50, color=C[1], label='вхідні нейрони')
ax.set_title('в) зміщення прихованих нейронів (x, y)')
ax.legend(fontsize=8, frameon=False, loc='lower right')
ax.set_aspect('equal', 'datalim')
plt.savefig(f'{OUT}/fig_moons.png'); plt.close()

# ---------------------------------------------------------------- 3. основне порівняння на цифрах
print('3. Розпізнавання рукописних цифр: порівняння моделей')
RC = 0.8
configs = {
    'MLP 64-64-10': lambda s: (MLP([64, 64, 10], seed=s), 0.005),
    'MLP 64-8-10': lambda s: (MLP([64, 8, 10], seed=s), 0.01),
    'Ізотропна, R=0.8, коорд. навч.': lambda s: (
        SpatialNet([64, 64, 10], P0, 'isotropic', cutoff=[RC, None], seed=s), lr_groups(0.02, 0.01, 0.01)),
    'Дипольна, R=0.8, коорд. фікс.': lambda s: (
        SpatialNet([64, 64, 10], P0, 'dipole', cutoff=[RC, None], seed=s), lr_groups(0.0, 0.01, 0.01)),
    'Дипольна, R=0.8, коорд. навч.': lambda s: (
        SpatialNet([64, 64, 10], P0, 'dipole', cutoff=[RC, None], seed=s), lr_groups(0.02, 0.01, 0.01)),
    'Дипольна, без обрізання, коорд. навч.': lambda s: (
        SpatialNet([64, 64, 10], P0, 'dipole', cutoff=None, seed=s), lr_groups(0.02, 0.01, 0.01)),
}
main, curves, keep = {}, {}, {}
for name, mk in configs.items():
    accs, tr_accs, times, sps = [], [], [], []
    for s in SEEDS:
        model, lr = mk(s)
        if isinstance(model, SpatialNet):
            model.trainable_pos = 'навч' in name
            P1_init = model.p['P1'].copy()
        t0 = time.time()
        h = train(model, Xtr, Ytr, Xte, yte, epochs=EPOCHS, lr=lr, seed=s)
        times.append((time.time() - t0) / EPOCHS)
        accs.append(h['test_acc'][-1]); tr_accs.append(h['train_acc'][-1])
        sps.append(model.sparsity() if isinstance(model, SpatialNet) else 1.0)
        if s == 0:
            curves[name] = h
            keep[name] = (model, P1_init if isinstance(model, SpatialNet) else None)
    main[name] = {'test_mean': float(np.mean(accs)), 'test_std': float(np.std(accs)),
                  'test_all': [float(a) for a in accs], 'train_mean': float(np.mean(tr_accs)),
                  'params': model.n_params(), 'density': float(np.mean(sps)),
                  'sec_per_epoch': float(np.mean(times))}
    print(f'   {name:40s} test={np.mean(accs)*100:.2f}±{np.std(accs)*100:.2f}%  '
          f'парам={model.n_params()}  зв\'язків={np.mean(sps)*100:.0f}%')
R['main'] = main

# криві навчання
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
show = ['MLP 64-64-10', 'Ізотропна, R=0.8, коорд. навч.', 'Дипольна, R=0.8, коорд. фікс.',
        'Дипольна, R=0.8, коорд. навч.']
for i, name in enumerate(show):
    axs[0].plot(curves[name]['loss'], color=C[i], lw=2, label=name)
    axs[1].plot(np.array(curves[name]['test_acc']) * 100, color=C[i], lw=2, label=name)
axs[0].set_yscale('log'); axs[0].set_xlabel('епоха'); axs[0].set_ylabel('функція втрат (лог. шкала)')
axs[1].set_xlabel('епоха'); axs[1].set_ylabel('точність на тесті, %'); axs[1].set_ylim(70, 100)
axs[0].legend(fontsize=8, frameon=False)
plt.savefig(f'{OUT}/fig_curves.png'); plt.close()

# положення прихованих нейронів до/після навчання на тлі середнього зображення
best, P1_init = keep['Дипольна, R=0.8, коорд. навч.']
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, P, title in ((axs[0], P1_init, 'а) до навчання'), (axs[1], best.p['P1'], 'б) після навчання')):
    ax.imshow(X.mean(0).reshape(8, 8), cmap='Greys', extent=(-8/7, 8/7, -8/7, 8/7), alpha=0.6)
    ax.scatter(P0[:, 0], P0[:, 1], s=6, color='#9c9c9c')
    ax.scatter(P[:, 0], P[:, 1], s=28, color=C[0], edgecolor='white', linewidth=0.6)
    k = int(np.argmin(np.abs(P[:, 2] - 0.4)))         # нейрон для показу зони зв'язку
    if abs(P[k, 2]) < RC:
        ax.add_patch(plt.Circle((P[k, 0], P[k, 1]), np.sqrt(RC**2 - P[k, 2]**2),
                                fill=False, ls='--', color=C[1]))
        ax.scatter([P[k, 0]], [P[k, 1]], s=40, color=C[1], zorder=5)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect('equal'); ax.grid(False)
    ax.set_title(title); ax.set_xlabel('x'); ax.set_ylabel('y')
plt.savefig(f'{OUT}/fig_positions.png'); plt.close()
R['positions'] = {
    'mean_abs_xy_init': float(np.abs(P1_init[:, :2]).mean()),
    'mean_abs_xy_final': float(np.abs(best.p['P1'][:, :2]).mean()),
    'mean_shift': float(np.linalg.norm(best.p['P1'] - P1_init, axis=1).mean()),
    'z_mean_final': float(best.p['P1'][:, 2].mean()), 'z_std_final': float(best.p['P1'][:, 2].std())}

# рецептивні поля: стовпці W1 як зображення 8×8
W1 = best.weights()[0]
order = np.argsort(-(W1 != 0).sum(0))[:24]              # нейрони з найбільшою кількістю зв'язків
R['hidden_conn'] = {'mean': float((W1 != 0).sum(0).mean()), 'min': int((W1 != 0).sum(0).min()),
                    'max': int((W1 != 0).sum(0).max())}
fig, axs = plt.subplots(3, 8, figsize=(10, 4))
for ax, j in zip(axs.ravel(), order):
    v = np.abs(W1[:, j]).max()                           # нормування кожного поля окремо
    ax.imshow(W1[:, j].reshape(8, 8), cmap='RdBu_r', vmin=-v, vmax=v)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('#cccccc')
plt.savefig(f'{OUT}/fig_receptive.png'); plt.close()

# матриця помилок
cm = confusion_matrix(yte, best.predict(Xte))
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(cm, cmap='Blues')
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8,
                    color='white' if cm[i, j] > cm.max() / 2 else '#333333')
ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.grid(False)
ax.set_xlabel('передбачений клас'); ax.set_ylabel('істинний клас')
plt.savefig(f'{OUT}/fig_confusion.png'); plt.close()
R['confusion'] = cm.tolist()
R['best_seed0_test'] = float((best.predict(Xte) == yte).mean())

# ---------------------------------------------------------------- 4. вплив радіуса обрізання
print('4. Вплив радіуса обрізання R')
sweep = {}
for rc in [0.6, 0.7, 0.8, 0.9, 1.0, 1.2, None]:
    for tp in (False, True):
        accs, sps = [], []
        for s in SEEDS[:3]:
            net = SpatialNet([64, 64, 10], P0, 'dipole', cutoff=[rc, None], seed=s)
            net.trainable_pos = tp
            h = train(net, Xtr, Ytr, Xte, yte, epochs=EPOCHS,
                      lr=lr_groups(0.02 if tp else 0.0, 0.01, 0.01), seed=s)
            accs.append(h['test_acc'][-1])
            W1 = net.weights()[0]
            sps.append(float((W1 != 0).mean()))
        key = f'{rc}_{"train" if tp else "fixed"}'
        sweep[key] = {'R': rc, 'trainable': tp, 'acc': float(np.mean(accs)),
                      'acc_std': float(np.std(accs)), 'density_W1': float(np.mean(sps))}
        print(f'   R={rc}  коорд.{"навч" if tp else "фікс"}  acc={np.mean(accs)*100:.2f}%  '
              f'щільність W1={np.mean(sps)*100:.0f}%')
R['sweep'] = sweep

fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
rcs = [0.6, 0.7, 0.8, 0.9, 1.0, 1.2]
for i, (tp, lab) in enumerate(((False, 'координати фіксовані'), (True, 'координати оптимізуються'))):
    acc = [sweep[f'{r}_{"train" if tp else "fixed"}']['acc'] * 100 for r in rcs]
    std = [sweep[f'{r}_{"train" if tp else "fixed"}']['acc_std'] * 100 for r in rcs]
    den = [sweep[f'{r}_{"train" if tp else "fixed"}']['density_W1'] * 100 for r in rcs]
    axs[0].errorbar(rcs, acc, yerr=std, color=C[i], lw=2, marker='o', ms=6, capsize=3, label=lab)
    axs[1].plot(rcs, den, color=C[i], lw=2, marker='o', ms=6, label=lab)
axs[0].set_xlabel('радіус обрізання R'); axs[0].set_ylabel('точність на тесті, %')
axs[1].set_xlabel('радіус обрізання R'); axs[1].set_ylabel("частка ненульових зв'язків W₁, %")
axs[0].legend(fontsize=8, frameon=False)
plt.savefig(f'{OUT}/fig_cutoff.png'); plt.close()

json.dump(R, open(f'{OUT}/results.json', 'w'), ensure_ascii=False, indent=1)
print('Готово: results/results.json')
