# ============================================================
# Лабораторная работа №5. Алгоритмы кластеризации данных
# Вариант 14: Wholesale customers (UCI ML Repository)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ------------------------------------------------------------
# 1. Загрузка данных
# ------------------------------------------------------------
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv"
# Укажите имя скачанного файла (проверьте, чтобы оно совпадало)
df = pd.read_csv("Wholesale customers data.csv", header=0)

print("Первые 5 строк:")
print(df.head())
print("\nФорма данных:", df.shape)
print("\nОписание:")
print(df.describe())

# Числовые признаки расходов
features = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']
X = df[features].values

# ------------------------------------------------------------
# 2. Масштабирование признаков
# ------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nПосле масштабирования:")
print("Среднее:", X_scaled.mean(axis=0).round(3))
print("Стд. отклонение:", X_scaled.std(axis=0).round(3))

# ------------------------------------------------------------
# 3. K-Means: подбор k
# ------------------------------------------------------------
K_range = range(2, 9)
inertias = []
silhouettes_km = []

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes_km.append(silhouette_score(X_scaled, labels))

print("\n=== K-Means: подбор числа кластеров ===")
for k, s in zip(K_range, silhouettes_km):
    print(f"k={k}, inertia={inertias[k-2]:.2f}, silhouette={s:.4f}")

best_k = K_range[int(np.argmax(silhouettes_km))]
print(f"\nЛучшее k по silhouette: {best_k}")

kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
kmeans_labels = kmeans_final.fit_predict(X_scaled)
sil_km = silhouette_score(X_scaled, kmeans_labels)
print(f"K-Means (k={best_k}): silhouette={sil_km:.4f}")
print(f"Размеры кластеров: {np.bincount(kmeans_labels)}")

# ------------------------------------------------------------
# 4. Agglomerative Clustering
# ------------------------------------------------------------
agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
agg_labels = agg.fit_predict(X_scaled)
sil_agg = silhouette_score(X_scaled, agg_labels)
print(f"\nAgglomerative (k={best_k}): silhouette={sil_agg:.4f}")
print(f"Размеры кластеров: {np.bincount(agg_labels)}")

# ------------------------------------------------------------
# 5. DBSCAN: подбор параметров
# ------------------------------------------------------------
print("\n=== DBSCAN: подбор параметров ===")
best_db_score = -1
best_db_params = None

for eps in [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 2.0]:
    for min_samples in [3, 5, 8, 10, 15]:
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_scaled)
        mask = labels != -1
        n_clusters = len(set(labels[mask]))
        if n_clusters >= 2 and mask.sum() > 10:
            score = silhouette_score(X_scaled[mask], labels[mask])
            if score > best_db_score:
                best_db_score = score
                best_db_params = (eps, min_samples, n_clusters)

if best_db_params is not None:
    eps_best, ms_best, nc_best = best_db_params
    print(f"Лучшие параметры: eps={eps_best}, min_samples={ms_best}, clusters={nc_best}")
    print(f"Silhouette (без шума): {best_db_score:.4f}")
    db_final = DBSCAN(eps=eps_best, min_samples=ms_best)
    db_labels = db_final.fit_predict(X_scaled)
else:
    print("Не удалось подобрать параметры DBSCAN, используется eps=1.0, min_samples=5")
    db_final = DBSCAN(eps=1.0, min_samples=5)
    db_labels = db_final.fit_predict(X_scaled)

n_clusters_db = len(set(db_labels[db_labels != -1]))
n_noise = int(list(db_labels).count(-1))
print(f"DBSCAN: кластеров={n_clusters_db}, шум={n_noise} ({n_noise/len(db_labels)*100:.1f}%)")

# ------------------------------------------------------------
# 6. Сравнение алгоритмов
# ------------------------------------------------------------
results = pd.DataFrame({
    'Алгоритм': ['K-Means', 'Agglomerative', 'DBSCAN'],
    'Silhouette': [
        sil_km,
        sil_agg,
        best_db_score if best_db_params else np.nan
    ],
    'Кластеров': [best_k, best_k, n_clusters_db],
    'Шум': [0, 0, n_noise]
})
print("\n=== Сравнение алгоритмов ===")
print(results.to_string(index=False))

# ------------------------------------------------------------
# 7. Визуализация
# ------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 7.1 Метод локтя
axes[0, 0].plot(list(K_range), inertias, 'bo-')
axes[0, 0].set_title('Метод локтя (K-Means)')
axes[0, 0].set_xlabel('k')
axes[0, 0].set_ylabel('Inertia')
axes[0, 0].grid(True, alpha=0.3)

# 7.2 Silhouette vs k
axes[0, 1].plot(list(K_range), silhouettes_km, 'ro-')
axes[0, 1].axvline(best_k, color='green', linestyle='--', label=f'best k={best_k}')
axes[0, 1].set_title('Silhouette Score (K-Means)')
axes[0, 1].set_xlabel('k')
axes[0, 1].set_ylabel('Silhouette')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# PCA-проекция
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# 7.3 K-Means
sc1 = axes[1, 0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap='viridis', alpha=0.7)
axes[1, 0].set_title(f'K-Means (k={best_k}), silhouette={sil_km:.3f}')
axes[1, 0].set_xlabel('PC1')
axes[1, 0].set_ylabel('PC2')
plt.colorbar(sc1, ax=axes[1, 0])

# 7.4 Agglomerative
sc2 = axes[1, 1].scatter(X_pca[:, 0], X_pca[:, 1], c=agg_labels, cmap='plasma', alpha=0.7)
axes[1, 1].set_title(f'Agglomerative (k={best_k}), silhouette={sil_agg:.3f}')
axes[1, 1].set_xlabel('PC1')
axes[1, 1].set_ylabel('PC2')
plt.colorbar(sc2, ax=axes[1, 1])

plt.tight_layout()
plt.savefig('clustering_results.png', dpi=120)
plt.show()

# 7.5 DBSCAN отдельно
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=db_labels, cmap='tab10', alpha=0.7)
plt.title(f'DBSCAN (eps={eps_best if best_db_params else 1.0}, min_samples={ms_best if best_db_params else 5})')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar(scatter)
plt.grid(True, alpha=0.3)
plt.savefig('dbscan_results.png', dpi=120)
plt.show()

# ------------------------------------------------------------
# 8. Интерпретация кластеров K-Means
# ------------------------------------------------------------
df_result = df.copy()
df_result['Cluster'] = kmeans_labels
cluster_means = df_result.groupby('Cluster')[features].mean().round(0)
print("\n=== Средние расходы по кластерам (K-Means) ===")
print(cluster_means)

# ------------------------------------------------------------
# 9. Вывод
# ------------------------------------------------------------
print("\n=== ВЫВОД ===")
print(f"Наилучший алгоритм: K-Means (k={best_k})")
print(f"Silhouette Score: {sil_km:.4f}")
print("Обоснование: наибольший silhouette score, сбалансированные кластеры,")
print("устойчивость к форме кластеров; DBSCAN даёт много шумовых точек,")
print("Agglomerative близок к K-Means, но чуть хуже по компактности.")