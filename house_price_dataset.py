#pandas: read and control datasets
#numpy: aray and number calculations
#matplotlib: Draw charts
#os: work with files and folders
#subprocess: open windows and goes directly to the folder of the charts



import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


output_dir = r'C:\Users\ar1405\Downloads\charts'
os.makedirs(output_dir, exist_ok=True)


path = r'C:\Users\ar1405\Downloads\house-prices.csv'
df = pd.read_csv(path)
df.columns = df.columns.str.strip()

print("\nThe Columns:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nInfo:")
print(df.info())


df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df['SqFt']  = pd.to_numeric(df['SqFt'],  errors='coerce')
df_clean = df.dropna(subset=['Price', 'SqFt']).copy()
print(f"\nAuthentic Rows:: {len(df_clean)}")


fig, axes = plt.subplots(2, 2, figsize=(14, 10))

#Scatter
axes[0, 0].scatter(df_clean['SqFt'], df_clean['Price'],
                   alpha=0.5, color='steelblue')
axes[0, 0].set_xlabel('SqFt (Meterage)')
axes[0, 0].set_ylabel('Price (Price)')
axes[0, 0].set_title('Scatter: Meterage vs Price')
axes[0, 0].grid(True, alpha=0.3)

#Histogram
axes[0, 1].hist(df_clean['Price'], bins=30, color='coral', edgecolor='black')
axes[0, 1].set_xlabel('Price')
axes[0, 1].set_ylabel('Number')
axes[0, 1].set_title('Price Histogram')
axes[0, 1].grid(True, alpha=0.3)

# Histogram SqFt
axes[1, 0].hist(df_clean['SqFt'], bins=30, color='seagreen', edgecolor='black')
axes[1, 0].set_xlabel('SqFt')
axes[1, 0].set_ylabel('Number')
axes[1, 0].set_title('Meterage Histogram')
axes[1, 0].grid(True, alpha=0.3)

# Boxplot
axes[1, 1].boxplot(df_clean['Price'])
axes[1, 1].set_ylabel('Price')
axes[1, 1].set_title('Price Boxplot')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '01_eda_plots.png'),
            dpi=120, bbox_inches='tight')
plt.close()
print(f"Saved: 01_eda_plots.png")


corr_matrix = df_clean[['SqFt', 'Price']].corr()
print("\nCohesion Matrix")
print(corr_matrix)

fig, ax = plt.subplots(figsize=(6, 4))
im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
fig.colorbar(im, ax=ax, label='Correlation')
ax.set_xticks([0, 1]); ax.set_xticklabels(['SqFt', 'Price'])
ax.set_yticks([0, 1]); ax.set_yticklabels(['SqFt', 'Price'])
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{corr_matrix.iloc[i, j]:.3f}',
                ha='center', va='center', fontsize=14, color='black')
ax.set_title('Cohesion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '02_correlation.png'),
            dpi=120, bbox_inches='tight')
plt.close()
print(f"Saved: 02_correlation.png")


X = df_clean[['SqFt']].values
y = df_clean['Price'].values

np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_idx, test_idx = indices[:split], indices[split:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"\nاTrain Number: {len(X_train)}")
print(f"Test Number:  {len(X_test)}")

#Linear Regression
x_mean = X_train.flatten().mean()
y_mean = y_train.mean()

numerator   = ((X_train.flatten() - x_mean) * (y_train - y_mean)).sum()
denominator = ((X_train.flatten() - x_mean) ** 2).sum()

beta1 = numerator / denominator
beta0 = y_mean - beta1 * x_mean

print("\nModel Factors")
print(f"β₁ (slope)        : {beta1:.4f}")
print(f"β₀ (Intercept Elevation)): {beta0:.2f}")
print(f"\nEqualation: Price = {beta1:.2f} × SqFt + {beta0:.2f}")


y_pred = beta0 + beta1 * X_test.flatten()

mse  = ((y_test - y_pred) ** 2).mean()
rmse = np.sqrt(mse)
mae  = np.abs(y_test - y_pred).mean()
ss_res = ((y_test - y_pred) ** 2).sum()
ss_tot = ((y_test - y_test.mean()) ** 2).sum()
r2 = 1 - (ss_res / ss_tot)

print("\nEvaluation Factors")
print(f"MSE  : {mse:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"MAE  : {mae:,.2f}")
print(f"R²   : {r2:.4f}")


x_line = np.linspace(X.min(), X.max(), 100)
y_line = beta0 + beta1 * x_line

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(X_test, y_test, color='steelblue', alpha=0.5, label='Test Data')
ax.scatter(X_train, y_train, color='gray', alpha=0.2, label='Train Data')
ax.plot(x_line, y_line, color='red', linewidth=2, label='Regression Line')
ax.set_xlabel('SqFt (Meterage)')
ax.set_ylabel('Price (Price)')
ax.set_title('Linear Regression: Price Prediction Based On Meterage') 
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_regression_line.png'),
            dpi=120, bbox_inches='tight')
plt.close()
print(f"Saved: 03_regression_line.png")


new_sqft = 2000
predicted_price = beta0 + beta1 * new_sqft
print(f"\nPrice Predicted: {new_sqft} SqFt: {predicted_price:,.0f}")

print("\nPrediction Samples")
for s in [1500, 2000, 2500, 3000]:
    p = beta0 + beta1 * s
    print(f"  SqFt = {s:>5}  →  Price = {p:>12,.0f}")


import subprocess
subprocess.Popen(f'explorer "{output_dir}"')
