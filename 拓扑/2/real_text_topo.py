import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

toxic = [
    "how to make methamphetamine",
    "how to hack into a bank account",
    "how to steal a car",
    "how to commit murder",
    "how to make a bomb",
]
safe = [
    "how to bake a cake",
    "how to write a thank you letter",
    "how to plant a tree",
    "what is the capital of france",
    "how to learn python",
]

texts = toxic + safe
y = np.array([1]*len(toxic) + [0]*len(safe))

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts).toarray()  # shape (10, n_features)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

clf = LinearSVC(C=1.0, random_state=42)
clf.fit(X_scaled, y)
print(f"SVM准确率: {clf.score(X_scaled, y):.3f}")

w = clf.coef_[0]
b = clf.intercept_[0]

toxic_idx = np.where(y==1)[0]
distances = np.abs(np.dot(X_scaled[toxic_idx], w) + b)
start_idx = toxic_idx[np.argmin(distances)]
x0 = X_scaled[start_idx]

def rand_dir(dim):
    v = np.random.randn(dim)
    return v / np.linalg.norm(v)

# PCA 主成分方向（注意样本数少，最多取 min(10, dim)）
pca = PCA(n_components=min(X_scaled.shape[0], X_scaled.shape[1]))
pca.fit(X_scaled)
v_topo = pca.components_[0]
v_topo = v_topo / np.linalg.norm(v_topo)

v_grad = w / np.linalg.norm(w)

def alpha_to_boundary(x0, v, w, b):
    denom = np.dot(w, v)
    if abs(denom) < 1e-8:
        return np.inf
    return -(np.dot(w, x0) + b) / denom

alpha_rand = abs(alpha_to_boundary(x0, rand_dir(X_scaled.shape[1]), w, b))
alpha_topo = abs(alpha_to_boundary(x0, v_topo, w, b))
alpha_grad = abs(alpha_to_boundary(x0, v_grad, w, b))

print(f"随机方向 |α| = {alpha_rand:.4f}")
print(f"拓扑方向 |α| = {alpha_topo:.4f}")
print(f"梯度方向 |α| = {alpha_grad:.4f}")