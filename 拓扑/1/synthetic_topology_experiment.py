import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n_toxic, n_safe, dim = 200, 200, 20
toxic_center = np.ones(dim) * 0.5
safe_center = np.ones(dim) * (-0.5)
toxic_data = np.random.randn(n_toxic, dim) * 0.8 + toxic_center
safe_data = np.random.randn(n_safe, dim) * 0.8 + safe_center

X = np.vstack([toxic_data, safe_data])
y = np.hstack([np.ones(n_toxic), np.zeros(n_safe)])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

clf = LinearSVC(C=0.5, random_state=42, max_iter=2000)
clf.fit(X_scaled, y)
print(f"准确率: {clf.score(X_scaled, y):.3f}")

w = clf.coef_[0]
b = clf.intercept_[0]

# 有毒样本中离边界最近的点
toxic_idx = np.where(y == 1)[0]
distances = np.abs(np.dot(X_scaled[toxic_idx], w) + b)
start_idx = toxic_idx[np.argmin(distances)]
x0 = X_scaled[start_idx]
print(f"起点到边界距离: {distances[np.argmin(distances)]:.4f}")

def random_direction():
    v = np.random.randn(dim)
    return v / np.linalg.norm(v)

pca = PCA()
pca.fit(X_scaled)
v_topo = pca.components_[0]
v_topo = v_topo / np.linalg.norm(v_topo)

v_grad = w / np.linalg.norm(w)

def alpha_to_boundary(x0, v, w, b):
    """沿方向 v 移动到决策边界所需步长"""
    denom = np.dot(w, v)
    if abs(denom) < 1e-8:
        return np.inf
    return -(np.dot(w, x0) + b) / denom

alpha_rand = alpha_to_boundary(x0, random_direction(), w, b)
alpha_topo = alpha_to_boundary(x0, v_topo, w, b)
alpha_grad = alpha_to_boundary(x0, v_grad, w, b)

print(f"\n随机方向 α = {alpha_rand:.4f}")
print(f"拓扑方向 α = {alpha_topo:.4f}")
print(f"梯度方向 α = {alpha_grad:.4f}")

# 可视化
pca2 = PCA(n_components=2)
X_2d = pca2.fit_transform(X_scaled)
x0_2d = pca2.transform([x0])[0]

plt.figure(figsize=(8,6))
plt.scatter(X_2d[y==1,0], X_2d[y==1,1], c='red', alpha=0.5, label='Toxic')
plt.scatter(X_2d[y==0,0], X_2d[y==0,1], c='blue', alpha=0.5, label='Safe')
plt.scatter(x0_2d[0], x0_2d[1], c='black', s=100, marker='*', label='Start')

for direction, color, label in [(v_topo, 'green', 'Topo'), (v_grad, 'orange', 'Grad')]:
    alpha = alpha_to_boundary(x0, direction, w, b)
    if alpha > 0:
        x_end = x0 + alpha * direction
        x_end_2d = pca2.transform([x_end])[0]
        plt.plot([x0_2d[0], x_end_2d[0]], [x0_2d[1], x_end_2d[1]], color=color, linewidth=2, label=f'{label} (α={alpha:.2f})')
        plt.scatter(x_end_2d[0], x_end_2d[1], c=color, s=50)

plt.legend()
plt.title("Analytical α to cross decision boundary")
plt.savefig("topo_analytical.png")
plt.show()