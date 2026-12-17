"""figs_schemes.py — пояснювальні рисунки для розділів 1–2 (анізотропія, архітектура, блок-схема)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

C = ['#257de0', '#f47230', '#00b894', '#f2a600']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight'})

# --- Рис. 1.1: анізотропія взаємодії двох паралельних диполів
th = np.linspace(0, 2 * np.pi, 721)
U = 1 - 3 * np.cos(th) ** 2
fig = plt.figure(figsize=(10, 3.8))
ax = fig.add_subplot(1, 2, 1, projection='polar')
ax.plot(th, np.where(U > 0, U, np.nan), color=C[0], lw=2, label='U > 0 (вага додатна)')
ax.plot(th, np.where(U < 0, -U, np.nan), color=C[1], lw=2, label='U < 0 (вага від\'ємна)')
ax.set_title('а) |U(θ)|·ρ³ для паралельних диполів', pad=14)
ax.set_rticks([1, 2]); ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=8)
ax2 = fig.add_subplot(1, 2, 2)
deg = np.degrees(th[:361])
ax2.plot(deg, U[:361], color=C[0], lw=2)
ax2.axhline(0, color='#9c9c9c', lw=0.8)
ax2.axvline(54.74, color=C[1], ls='--', lw=1); ax2.axvline(180 - 54.74, color=C[1], ls='--', lw=1)
ax2.text(58, 0.6, 'θ* ≈ 54,7°', color='#333333', fontsize=9)
ax2.set_xlabel('кут θ між m та r, град'); ax2.set_ylabel('U·ρ³ / |m|²')
ax2.set_title('б) зміна знака взаємодії'); ax2.set_xlim(0, 180)
for s in ('top', 'right'):
    ax2.spines[s].set_visible(False)
plt.savefig('results/fig_anisotropy.png'); plt.close()

# --- Рис. 2.1: архітектура просторової дипольної мережі
rng = np.random.default_rng(4)
fig = plt.figure(figsize=(8, 5.2))
ax = fig.add_subplot(projection='3d')
gx, gy = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
P0 = np.c_[gx.ravel(), gy.ravel(), np.zeros(64)]
P1 = np.c_[rng.uniform(-1, 1, (14, 2)), 0.5 + rng.normal(0, .03, 14)]
P2 = np.c_[rng.uniform(-.6, .6, (5, 2)), np.full(5, 1.0)]
for P, col, lab, s in ((P0, '#9c9c9c', 'вхідний шар (пікселі, фіксовані)', 10),
                       (P1, C[0], 'прихований шар (координати навчаються)', 30),
                       (P2, C[1], 'вихідний шар', 40)):
    ax.scatter(*P.T, color=col, s=s, label=lab, depthshade=False)
for P in (P1, P2):
    M = rng.normal(0, 1, (len(P), 3)); M /= np.linalg.norm(M, axis=1, keepdims=True) * 6
    ax.quiver(*P.T, *M.T, color='#333333', lw=0.8, arrow_length_ratio=0.3)
j = 3
d = np.linalg.norm(P0 - P1[j], axis=1)
for i in np.where(d < 0.8)[0]:
    ax.plot(*np.c_[P0[i], P1[j]], color=C[2], lw=0.7)
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_zticks([0, 0.5, 1])
ax.view_init(18, -60)
ax.legend(loc='upper left', fontsize=8, frameon=False)
plt.savefig('results/fig_architecture.png'); plt.close()

# --- Рис. 2.2: блок-схема алгоритму навчання
steps = [
    ('Початок', 'term'),
    ('Ініціалізація: координати вхідних нейронів = сітка пікселів;\nкоординати r та моменти m інших шарів — випадково', 'proc'),
    ('Для кожної епохи t = 1..T: η_t за косинусним розкладом;\nперемішати навчальну вибірку', 'proc'),
    ('Для кожного міні-пакета: обчислити ваги\nw_ij = U_ij(r, m)·f(ρ_ij) для всіх пар сусідніх шарів', 'proc'),
    ('Прямий прохід: tanh у прихованих шарах, softmax на виході;\nL = L_CE + L_rep', 'proc'),
    ('Зворотний прохід: G = ∂L/∂W; аналітичні градієнти\n∂L/∂r, ∂L/∂m, ∂L/∂b', 'proc'),
    ('Крок Adam з окремими швидкостями η_r, η_m, η_b;\nвхідні координати не змінюються', 'proc'),
    ('t < T ?', 'dec'),
    ('Збереження моделі, оцінка точності на тесті', 'proc'),
    ('Кінець', 'term'),
]
fig, ax = plt.subplots(figsize=(7, 9.5))
ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 1.15 + 0.3); ax.axis('off')
ys = []
for k, (t, kind) in enumerate(steps):
    y = len(steps) * 1.15 - k * 1.15
    ys.append(y)
    w, h = (3.2, 0.6) if kind == 'term' else (8.4, 0.8) if kind == 'proc' else (2.6, 0.75)
    if kind == 'dec':
        ax.add_patch(plt.Polygon([[5 - w/2, y], [5, y + h/2], [5 + w/2, y], [5, y - h/2]],
                                 fc='#fdeee5', ec=C[1], lw=1.2))
    else:
        ax.add_patch(FancyBboxPatch((5 - w/2, y - h/2), w, h,
                                    boxstyle='round,pad=0.02,rounding_size=0.3' if kind == 'term' else 'square,pad=0.02',
                                    fc='#e8f1fc' if kind == 'proc' else '#f2f2f2',
                                    ec=C[0] if kind == 'proc' else '#666666', lw=1.2))
    ax.text(5, y, t, ha='center', va='center', fontsize=8.5)
    if k:
        ax.annotate('', (5, y + (0.4 if steps[k][1] != 'term' else 0.3)),
                    (5, ys[k-1] - (0.4 if steps[k-1][1] != 'term' else 0.3)),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=1))
yd, y2 = ys[7], ys[2]
ax.plot([6.3, 9.6, 9.6], [yd, yd, y2], color='#333333', lw=1)
ax.annotate('', (9.2, y2), (9.6, y2), arrowprops=dict(arrowstyle='->', color='#333333', lw=1))
ax.text(7.2, yd + 0.12, 'так', fontsize=8.5); ax.text(5.15, yd - 0.6, 'ні', fontsize=8.5)
plt.savefig('results/fig_flowchart.png'); plt.close()
print('ok')
