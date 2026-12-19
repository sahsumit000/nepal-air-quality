"""Train and compare models. Chronological split (last 20% of time = test)."""
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from aqi import pm25_to_aqi, CATEGORIES

df = pd.read_csv("data/air_quality.csv", parse_dates=["datetime"]).sort_values("datetime")
df["month"], df["hour"] = df.datetime.dt.month, df.datetime.dt.hour
df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*df.hour/24), np.cos(2*np.pi*df.hour/24)
df["month_sin"], df["month_cos"] = np.sin(2*np.pi*df.month/12), np.cos(2*np.pi*df.month/12)
X = pd.get_dummies(df[["city","temp","rh","wind","rain","blh","fire","hour_sin","hour_cos","month_sin","month_cos"]], columns=["city"])
y = np.log1p(df.pm25)
cut = df.datetime.quantile(.8); tr, te = (df.datetime <= cut), (df.datetime > cut)

models = {"Ridge (baseline)": Ridge(alpha=1.0),
          "Random Forest": RandomForestRegressor(150, min_samples_leaf=5, n_jobs=-1, random_state=0),
          "Gradient Boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=.08, random_state=0)}
rows, best, best_r2 = [], None, -9
for name, m in models.items():
    m.fit(X[tr], y[tr]); p = np.expm1(m.predict(X[te])); t = df.pm25[te]
    r2 = r2_score(t, p)
    rows.append(dict(model=name, MAE=mean_absolute_error(t, p), RMSE=mean_squared_error(t, p)**.5, R2=r2))
    if r2 > best_r2: best, best_r2, best_name, best_pred = m, r2, name, p
res = pd.DataFrame(rows).round(3); print(res.to_string(index=False)); res.to_csv("reports/metrics.csv", index=False)

true_cat = [pm25_to_aqi(v)[1] for v in df.pm25[te]]; pred_cat = [pm25_to_aqi(v)[1] for v in best_pred]
print(f"\nBest: {best_name} | AQI category accuracy: {np.mean(np.array(true_cat)==np.array(pred_cat)):.1%}")
joblib.dump(dict(model=best, columns=list(X.columns)), "models/best_model.joblib")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
s = df[te & (df.city == "Kathmandu")].iloc[:24*14]
ax[0].plot(s.datetime, s.pm25, label="Actual"); ax[0].plot(s.datetime, best_pred[(df[te].city == "Kathmandu").values][:24*14], label="Predicted")
ax[0].set_title(f"Kathmandu, {best_name}: 14 test days"); ax[0].set_ylabel("PM2.5 (ug/m3)"); ax[0].legend(); ax[0].tick_params(axis="x", rotation=30)
if hasattr(best, "feature_importances_"):
    imp = pd.Series(best.feature_importances_, X.columns).sort_values().tail(10); imp.plot.barh(ax=ax[1]); ax[1].set_title("Top feature importances")
else:
    ax[1].scatter(df.pm25[te], best_pred, s=2, alpha=.2); ax[1].set_title("Actual vs predicted")
plt.tight_layout(); plt.savefig("reports/results.png", dpi=120)
