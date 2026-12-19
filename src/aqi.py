"""PM2.5 (ug/m3) -> US EPA AQI (2024 breakpoints)."""
BREAKPOINTS = [(0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
               (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
CATEGORIES = ["Good", "Moderate", "Unhealthy for sensitive groups",
              "Unhealthy", "Very unhealthy", "Hazardous"]

def pm25_to_aqi(pm):
    pm = int(pm * 10) / 10
    for i, (lo, hi, a_lo, a_hi) in enumerate(BREAKPOINTS):
        if pm <= hi or i == len(BREAKPOINTS) - 1:
            aqi = (a_hi - a_lo) / (hi - lo) * (max(pm, lo) - lo) + a_lo
            return round(min(aqi, 500)), CATEGORIES[i]
