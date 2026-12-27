"""SHAP-based explainability for market risk: synthetic data, XGBoost, force and summary plots."""
import numpy as np, pandas as pd, xgboost as xgb, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

SEED = 42
np.random.seed(SEED)
n = 2000
volatility = np.random.normal(20, 5, n)
trading_volume = np.random.normal(1_000_000, 200_000, n)
interest_rates = np.random.normal(2.0, 0.5, n)
sector_performance = np.random.normal(0.05, 0.02, n)
noise = np.random.normal(0, 4, n)
risk_score = (60 + 1.8 * volatility + 0.000015 * trading_volume
              - 10.0 * interest_rates - 300.0 * sector_performance + noise)

X = pd.DataFrame({"volatility": volatility, "trading_volume": trading_volume,
                  "interest_rates": interest_rates, "sector_performance": sector_performance})
y = pd.Series(risk_score)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

model = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED)
model.fit(X_train, y_train)
pred = model.predict(X_test)
r2 = 1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
rmse = float(np.sqrt(np.mean((y_test - pred) ** 2)))
print(f"Test R^2: {r2:.4f}  RMSE: {rmse:.3f}")

explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
sv = explainer(X_test)
base = float(np.ravel(explainer.expected_value)[0])
idx = 0
print("Base value:", round(base, 2))
print("Instance prediction:", round(float(model.predict(X_test.iloc[[idx]])[0]), 2))

r = X_test.iloc[idx]
labels = [f"{r['volatility']:.1f}", f"{int(round(r['trading_volume'], -3)):,}",
          f"{r['interest_rates']:.2f}", f"{r['sector_performance']:.3f}"]

fx = base + float(sv.values[idx].sum())
shap.force_plot(base, sv.values[idx, :], np.array(labels, dtype=object), feature_names=list(X.columns),
                matplotlib=True, show=False, figsize=(15, 3.3), text_rotation=30)
fig = plt.gcf(); ax = plt.gca()
# drop axis ticks that would collide with the f(x) and base value annotations
ax.set_xticks([t for t in ax.get_xticks() if abs(t - fx) > 2.2 and abs(t - base) > 2.2])
fig.savefig("figures/fig1_force_plot.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

plt.rcParams.update({"font.size": 9})
shap.summary_plot(sv, X_test, feature_names=list(X.columns), show=False, plot_size=(5.6, 2.9))
plt.tight_layout()
plt.savefig("figures/fig2_summary_plot.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
