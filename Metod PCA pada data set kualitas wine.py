import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================
# 1. Membaca Data Excel
# ==========================
df = pd.read_excel(
    r"C:\Users\lubis\Downloads\Tugas Kelompok Almat\WineQT.xlsx"
)


# Menghapus spasi tersembunyi pada nama kolom
df.columns = df.columns.str.strip()

print("Ukuran Data:")
print(df.shape)

print("\nKolom Data:")
print(df.columns.tolist())

# ==========================
# 2. Ambil 6 Variabel
# ==========================
X = df[
    [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide"
    ]
]

# ==========================
# 3. Standardisasi Data
# ==========================
scaler = StandardScaler()

X_std = scaler.fit_transform(X)

std_df = pd.DataFrame(
    X_std,
    columns=X.columns
)

print("\n==============================")
print("HASIL STANDARDISASI")
print("==============================")
print(std_df)

# ==========================
# 4. Matriks Kovarians
# ==========================
cov_matrix = np.cov(X_std.T)

cov_df = pd.DataFrame(
    cov_matrix,
    index=X.columns,
    columns=X.columns
)

print("\n==============================")
print("MATRIKS KOVARIANS")
print("==============================")
print(cov_df)

# ==========================
# 5. Eigenvalue & Eigenvector
# ==========================
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

# Urutkan dari terbesar
idx = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print("\n==============================")
print("EIGENVALUE")
print("==============================")

for i, val in enumerate(eigenvalues):
    print(f"λ{i+1} = {val:.6f}")

print("\n==============================")
print("EIGENVECTOR")
print("==============================")

eigenvector_df = pd.DataFrame(
    eigenvectors,
    index=X.columns,
    columns=[
        "PC1","PC2","PC3",
        "PC4","PC5","PC6"
    ]
)

print(eigenvector_df)

# ==========================
# 6. PCA 6 -> 2 Dimensi
# ==========================
pca = PCA(n_components=2)

principal_components = pca.fit_transform(X_std)

# ==========================
# 7. Proporsi Varians
# ==========================
print("\n==============================")
print("PROPORSI VARIANS")
print("==============================")

for i, ratio in enumerate(
    pca.explained_variance_ratio_
):
    print(
        f"PC{i+1}: {ratio*100:.2f}%"
    )

print(
    "\nTotal Variansi PC1 + PC2 =",
    round(
        sum(
            pca.explained_variance_ratio_
        ) * 100,
        2
    ),
    "%"
)

# ==========================
# 8. Loading Matrix
# ==========================
loading_matrix = pd.DataFrame(
    pca.components_.T,
    columns=["PC1","PC2"],
    index=X.columns
)

print("\n==============================")
print("LOADING MATRIX")
print("==============================")
print(loading_matrix)

# ==========================
# 9. Hasil Proyeksi PCA
# ==========================
pca_df = pd.DataFrame(
    principal_components,
    columns=["PC1","PC2"]
)

print("\n==============================")
print("HASIL PROYEKSI PCA")
print("==============================")
print(pca_df.head(1143))

# ==========================
# 10. Simpan Hasil PCA
# ==========================
hasil = pd.concat(
    [df, pca_df],
    axis=1
)

hasil.to_excel(
    "hasil_PCA.xlsx",
    index=False
)

# ==========================
# 11. Visualisasi PCA
# ==========================
plt.figure(figsize=(10,7))

scatter = plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    c=np.arange(len(pca_df)),
    cmap="viridis",
    alpha=0.8
)

plt.colorbar(scatter, label="Index Data")

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA (6 Dimensi → 2 Dimensi)")
plt.grid(True)

plt.show()
