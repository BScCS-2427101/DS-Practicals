# T101 - Data Science Practical 9
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
def heading(number, title):
    print("\n" + "=" * 78)
    print(f"{number}. {title}")
    print("=" * 78)
def show_table(data):
    print(data.to_string(float_format=lambda x: f"{x:.4f}"))
def show_records(data):
    # Show all features in smaller groups to avoid IDLE line wrapping.
    for start in range(0, len(data.columns), 3):
        show_table(data.iloc[:5, start:start + 3])
        print()

# 1. Import the dataset
path = Path(r"C:\Users\rajde\OneDrive\Rajdeep's File\Data Science\Practical 9\catsvdogs.xlsx")
# Optional alternate path; otherwise look beside the program if needed.
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
elif not path.is_file():
    path = Path(__file__).resolve().parent / "catsvdogs.xlsx"
df = pd.read_excel(path, sheet_name="States")
df.columns = df.columns.str.strip()
# Short feature names for readable text output.
df = df.rename(columns={
    "Number of Households (in 1000)": "Households",
    "Percentage of households with pets": "Pet_Pct",
    "Number of Pet Households (in 1000)": "Pet_Households",
    "Percentage of Dog Owners": "Dog_Pct",
    "Dog Owning Households (1000s)": "Dog_Households",
    "Mean Number of Dogs per household": "Mean_Dogs",
    "Dog Population (in 1000)": "Dog_Population",
    "Percentage of Cat Owners": "Cat_Pct",
    "Cat Owning Households": "Cat_Households",
    "Mean Number of Cats": "Mean_Cats",
    "Cat Population": "Cat_Population"
})
heading(1, "ORIGINAL DATASET - FIRST FIVE RECORDS")
show_records(df)
print("Original dataset shape:", df.shape)

# 2. Select numerical features and prepare the data
heading(2, "FEATURE SELECTION AND PREPROCESSING")
# Location is an identifier, not a numerical input to PCA.
X = df.select_dtypes(include="number").copy()
print("Numerical features:", X.shape[1])
print("Excluded label    : Location")
print("Missing values before:", int(X.isna().sum().sum()))
# Median imputation is only needed if numerical values are missing.
X = X.fillna(X.median())
if X.isna().any().any():
    raise ValueError("A numerical column contains only missing values.")
print("Missing values after :", int(X.isna().sum().sum()))

# 3. Standardize the numerical features
heading(3, "STANDARDIZATION (Z-SCORE SCALING)")
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X),
                        columns=X.columns, index=X.index)
show_records(X_scaled)
verification = pd.DataFrame({
    "Mean": X_scaled.mean(),
    "Population_Std": X_scaled.std(ddof=0)
})
show_table(verification.round(4).replace(-0.0, 0.0))

# 4. Perform PCA and calculate explained variance
heading(4, "PRINCIPAL COMPONENT ANALYSIS")
pca = PCA(svd_solver="full")
scores = pca.fit_transform(X_scaled)
variance = pca.explained_variance_ratio_
cumulative = np.cumsum(variance)
components = np.arange(1, len(variance) + 1)
pc_names = [f"PC{i}" for i in components]
variance_table = pd.DataFrame({
    "Explained_%": variance * 100,
    "Cumulative_%": cumulative * 100
}, index=pc_names)
show_table(variance_table)

# 5. Select the minimum number of PCs retaining at least 95% variance
heading(5, "SELECTION OF PRINCIPAL COMPONENTS")
threshold = 0.95
k = int(np.searchsorted(cumulative, threshold) + 1)
k = min(k, len(variance))
reduced = pd.DataFrame(scores[:, :k],
                       columns=pc_names[:k], index=X.index)
print("Target explained variance :", f"{threshold * 100:.2f}%")
print("Original features         :", X.shape[1])
print("Selected components       :", k)
print("Retained variance         :", f"{cumulative[k-1] * 100:.4f}%")
print("Reduced dataset shape     :", reduced.shape)
print("Dimensionality reduction  :", f"{100*(1-k/X.shape[1]):.2f}%")

# 6. Display the transformed dataset
heading(6, "REDUCED DATASET - FIRST FIVE RECORDS")
show_table(pd.concat([df[["Location"]], reduced], axis=1).head())

# 7. Final output summary
heading(7, "FINAL PCA SUMMARY")
print("Original dataset shape :", df.shape)
print("PCA input shape        :", X.shape)
print("Reduced dataset shape  :", reduced.shape)
print("Selected components    :", k)
print("Variance retained      :", f"{cumulative[k-1] * 100:.4f}%")
print("PC1 + PC2 variance     :", f"{cumulative[1] * 100:.4f}%")
print("=" * 78)

# -------------------- Graphical visualizations --------------------
# Figure 1: Explained variance of each individual component
fig1, ax = plt.subplots(figsize=(9, 5))
colors = ["#3879ac" if i <= k else "#bfc8d0" for i in components]
ax.bar(components, variance * 100, color=colors, edgecolor="white")
ax.set_xticks(components)
ax.set_xlabel("Principal component")
ax.set_ylabel("Explained variance (%)")
ax.set_title("Scree Plot - Explained Variance")
ax.grid(axis="y", alpha=0.25)
fig1.tight_layout()

# Figure 2: Cumulative variance and component selection
fig2, ax = plt.subplots(figsize=(9, 5))
ax.plot(components, cumulative * 100, marker="o", color="#297e73")
ax.axhline(threshold * 100, color="#c35d40", linestyle="--",
           label="95% variance threshold")
ax.axvline(k, color="#3879ac", linestyle=":",
           label=f"Selected components: {k}")
ax.scatter(k, cumulative[k-1] * 100, s=80, color="#3879ac", zorder=3)
ax.set_xticks(components)
ax.set_ylim(0, 105)
ax.set_xlabel("Number of principal components")
ax.set_ylabel("Cumulative explained variance (%)")
ax.set_title("Cumulative Explained Variance")
ax.legend(loc="lower right")
ax.grid(alpha=0.25)
fig2.tight_layout()

# Figure 3: Visualize the first two principal components
fig3, ax = plt.subplots(figsize=(9, 6))
ax.scatter(scores[:, 0], scores[:, 1], color="#3879ac",
           edgecolor="white", s=65, alpha=0.85)
distances = np.linalg.norm(scores[:, :2], axis=1)
for i in np.argsort(distances)[-5:]:
    ax.annotate(str(df["Location"].iloc[i]), (scores[i, 0], scores[i, 1]),
                xytext=(5, 5), textcoords="offset points", fontsize=8)
ax.axhline(0, color="gray", linewidth=0.7)
ax.axvline(0, color="gray", linewidth=0.7)
ax.set_xlabel(f"PC1 ({variance[0]*100:.2f}% variance)")
ax.set_ylabel(f"PC2 ({variance[1]*100:.2f}% variance)")
ax.set_title("PCA - Data in Reduced-Dimensional Space")
ax.grid(alpha=0.2)
ax.margins(0.15)
fig3.tight_layout()
plt.show()
