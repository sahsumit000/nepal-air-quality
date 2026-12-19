# Nepal Air Quality Prediction and Monitoring

Predicts PM2.5 and AQI for 11 major Nepali cities from environmental data
(temperature, humidity, wind, rain, mixing-layer height, fire hotspots, hour, season).

## Folder layout
```
nepal-air-quality/
├── index.html            Interactive dashboard (open in any browser, no install)
├── requirements.txt
├── data/air_quality.csv  SYNTHETIC sample data (replace with real data)
├── src/
│   ├── aqi.py            PM2.5 -> US EPA AQI
│   ├── generate_data.py  Builds the synthetic dataset
│   ├── train.py          Trains Ridge / Random Forest / Gradient Boosting, saves best
│   └── predict.py        Command-line prediction
├── models/               Saved model (best_model.joblib)
└── reports/              metrics.csv, results.png
```

## Run
```
pip install -r requirements.txt
python src/generate_data.py     # skip if you have real data
python src/train.py
python src/predict.py --city Kathmandu --month 12 --hour 8 --temp 8 --wind 1.5 --blh 400
```

## Using real data
Build `data/air_quality.csv` with columns `datetime, city, pm25, temp, rh, wind, rain, blh, fire`:
- PM2.5: OpenAQ (openaq.org) or Nepal DoEHM stations (pollution.gov.np)
- Weather and mixing height: ERA5 or Open-Meteo
- Fires: NASA FIRMS hotspot counts

## Honest limits
The sample data comes from the same formula the dashboard uses plus noise, so the
metrics show the pipeline works, not real-world accuracy. Retrain on station data
and report metrics from that. Use official readings for health decisions.
