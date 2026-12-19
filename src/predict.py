"""Example: python src/predict.py --city Kathmandu --month 12 --hour 8 --temp 8 --rh 65 --wind 1.5 --rain 0 --blh 400 --fire 20"""
import argparse, joblib, numpy as np, pandas as pd
from aqi import pm25_to_aqi
ap = argparse.ArgumentParser()
ap.add_argument("--city", default="Kathmandu"); ap.add_argument("--month", type=int, default=12); ap.add_argument("--hour", type=int, default=8)
for k, v in dict(temp=8, rh=65, wind=1.5, rain=0, blh=400, fire=20).items(): ap.add_argument("--" + k, type=float, default=v)
a = ap.parse_args()
bundle = joblib.load("models/best_model.joblib")
row = dict(temp=a.temp, rh=a.rh, wind=a.wind, rain=a.rain, blh=a.blh, fire=a.fire,
           hour_sin=np.sin(2*np.pi*a.hour/24), hour_cos=np.cos(2*np.pi*a.hour/24),
           month_sin=np.sin(2*np.pi*a.month/12), month_cos=np.cos(2*np.pi*a.month/12))
X = pd.DataFrame([row]).reindex(columns=bundle["columns"], fill_value=0); X["city_" + a.city] = 1
pm = float(np.expm1(bundle["model"].predict(X)[0])); aqi, cat = pm25_to_aqi(pm)
print(f"{a.city}: PM2.5 {pm:.1f} ug/m3 | AQI {aqi} ({cat})")
