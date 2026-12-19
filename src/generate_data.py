"""Create a SYNTHETIC hourly dataset for 11 Nepali cities (2 years).

Replace data/air_quality.csv with real data (OpenAQ / DoEHM PM2.5 joined with
ERA5 or Open-Meteo weather and NASA FIRMS fire counts) using the same columns
and train.py will work unchanged.
Columns: datetime, city, pm25, temp, rh, wind, rain, blh, fire
"""
import numpy as np, pandas as pd

CITIES = {  # name: (baseline PM2.5, valley factor, mean temp offset C)
    "Kathmandu": (40, 1.0, 0), "Lalitpur": (42, 1.0, 0), "Bhaktapur": (41, 1.0, 0),
    "Pokhara": (26, .8, 2), "Biratnagar": (50, .3, 8), "Birgunj": (68, .3, 8),
    "Bharatpur": (46, .3, 7), "Janakpur": (54, .3, 8), "Butwal": (52, .3, 7),
    "Nepalgunj": (56, .3, 8), "Dhangadhi": (49, .3, 8)}
SEAS = np.array([1.55, 1.35, 1.2, 1.1, .8, .5, .35, .35, .45, .75, 1.1, 1.5])

def make(seed=42):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h")
    frames = []
    for city, (base, valley, toff) in CITIES.items():
        m, h, doy = t.month.values - 1, t.hour.values, t.dayofyear.values
        temp = 14 + toff + 10 * np.sin(2 * np.pi * (doy - 110) / 365) + 5 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 2, len(t))
        monsoon = ((m >= 5) & (m <= 8)).astype(float)
        rain = rng.exponential(1, len(t)) * (monsoon * 8 + .3) * (rng.random(len(t)) < .15 + .5 * monsoon)
        rh = np.clip(55 + 25 * monsoon + 15 * np.sin(2 * np.pi * (h - 3) / 24) * -1 + rng.normal(0, 8, len(t)), 10, 100)
        wind = np.clip(1.5 + 2.5 * np.maximum(0, np.sin(np.pi * (h - 8) / 10)) + rng.normal(0, .8, len(t)), 0, 12)
        blh = np.clip(250 + 1100 * np.maximum(0, np.sin(np.pi * (h - 7) / 11)) * (.6 + .4 * np.sin(2 * np.pi * (doy - 90) / 365)) + rng.normal(0, 60, len(t)), 150, 2500)
        fire = np.clip(rng.poisson(5 + 90 * np.isin(m, [2, 3, 4]) + 25 * np.isin(m, [10, 11])), 0, 300)
        day = 1 + .22 * np.cos(2 * np.pi * (h - 9) / 12)
        inv = 1 + valley * np.clip((15 - temp) / 15, 0, 1) * np.clip((3 - wind) / 3, 0, 1) * .45
        pm = (base * SEAS[m] * day * np.clip(np.exp(-.14 * (wind - 2)), .3, 2.2) * np.exp(-.05 * rain)
              * (1 + .004 * (rh - 60)) * np.clip((800 / blh) ** .5, .55, 2) * inv + fire * .22 * np.where(SEAS[m] > .7, 1, .3))
        pm = np.maximum(2, pm * rng.lognormal(0, .18, len(t)))   # measurement/unmodelled noise
        frames.append(pd.DataFrame(dict(datetime=t, city=city, pm25=pm.round(1), temp=temp.round(1),
                                        rh=rh.round(0), wind=wind.round(1), rain=rain.round(1),
                                        blh=blh.round(0), fire=fire)))
    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    df = make(); df.to_csv("data/air_quality.csv", index=False)
    print(df.shape, "saved to data/air_quality.csv")
