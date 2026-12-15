import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

# =====================================================
# 1. SIMULATION SETTINGS
# =====================================================

rng = np.random.default_rng(42)

NUMBER_OF_DAYS = 30
FORECAST_DAYS = 7

SAMPLE_INTERVAL_MIN = 15
SIMULATION_INTERVAL_MIN = 1

TANK_CAPACITY = 200.0
MINIMUM_LEVEL = 80.0
INITIAL_LEVEL = 150.0

# Net water-level increase during charging.
# 120 cm increase in 60 minutes = 2 cm/min.
CHARGING_RATE = (TANK_CAPACITY - MINIMUM_LEVEL) / 60

# =====================================================
# 2. GENERATE HISTORICAL TANK DATA
# =====================================================

total_minutes = NUMBER_OF_DAYS * 24 * 60

actual_level = np.zeros(total_minutes)
measured_level = np.zeros(total_minutes)

pump_status = np.zeros(total_minutes)

actual_level[0] = INITIAL_LEVEL

pump_on = False

for i in range(1, total_minutes):

    previous_level = actual_level[i - 1]

    hour = (i // 60) % 24

    # -----------------------------------------------
    # Water discharge pattern
    # -----------------------------------------------

    if 0 <= hour < 6:
        outflow = rng.uniform(0, 0.03)

    elif 6 <= hour < 7:
        outflow = rng.uniform(0.03, 0.15)

    elif 7 <= hour < 9:
        outflow = rng.uniform(0.10, 0.40)

    elif 9 <= hour < 12:
        outflow = rng.uniform(0.02, 0.12)

    elif 12 <= hour < 13:
        outflow = rng.uniform(0.01, 0.08)

    elif 13 <= hour < 16:
        outflow = rng.uniform(0.55, 0.85)

    elif 16 <= hour < 18:
        outflow = rng.uniform(0.01, 0.08)

    elif 18 <= hour < 19:
        outflow = rng.uniform(0.03, 0.15)

    elif 19 <= hour < 21:
        outflow = rng.uniform(0.10, 0.40)

    else:
        outflow = rng.uniform(0.02, 0.10)

    # -----------------------------------------------
    # Pump control
    # -----------------------------------------------

    if previous_level <= MINIMUM_LEVEL:
        pump_on = True

    if previous_level >= TANK_CAPACITY:
        pump_on = False

    # -----------------------------------------------
    # Tank charging
    # -----------------------------------------------

    if pump_on:

        # Net increase remains 2 cm/min despite
        # simultaneous water discharge.
        new_level = previous_level + CHARGING_RATE

        # Equivalent gross inflow for record keeping
        inflow = CHARGING_RATE + outflow

    else:

        new_level = previous_level - outflow
        inflow = 0

    actual_level[i] = np.clip(
        new_level,
        0,
        TANK_CAPACITY
    )

    pump_status[i] = int(pump_on)

# =====================================================
# 3. GENERATE RADAR SENSOR MEASUREMENTS
# =====================================================

sensor_noise = rng.normal(
    0,
    0.3,
    total_minutes
)

measured_level = actual_level + sensor_noise

# Occasional radar measurement disturbances
outlier_indices = rng.choice(
    total_minutes,
    size=300,
    replace=False
)

measured_level[outlier_indices] += rng.normal(
    0,
    1.5,
    len(outlier_indices)
)

measured_level = np.clip(
    measured_level,
    0,
    TANK_CAPACITY
)

# =====================================================
# 4. SAMPLE EVERY 15 MINUTES
# =====================================================

sampling_steps = SAMPLE_INTERVAL_MIN

sample_indices = np.arange(
    0,
    total_minutes,
    sampling_steps
)

dates = pd.date_range(
    start="2026-01-01",
    periods=len(sample_indices),
    freq="15min"
)

data = pd.DataFrame({

    "Time": dates,

    "Actual_Level": actual_level[sample_indices],

    "Measured_Level": measured_level[sample_indices],

    "Pump_Status": pump_status[sample_indices]

})

data.to_csv("water_level_data.csv", index=False)

print("\nHistorical dataset generated.")
print(data.head())

# =====================================================
# 5. PREPARE TRAINING DATA
# =====================================================

measurements = data["Measured_Level"].values

# Previous measurements used as model inputs.
LAGS = [1, 2, 4, 8, 96, 192, 288]

MAX_LAG = max(LAGS)


def make_features(history, index):

    current_time = dates[0] + pd.Timedelta(
        minutes=index * SAMPLE_INTERVAL_MIN
    )

    hour = (
        current_time.hour
        + current_time.minute / 60
    )

    day_of_week = current_time.dayofweek

    features = {}

    for lag in LAGS:
        features[f"lag_{lag}"] = history[-lag]

    features["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    features["day_sin"] = np.sin(
        2 * np.pi * day_of_week / 7
    )

    features["day_cos"] = np.cos(
        2 * np.pi * day_of_week / 7
    )

    return features


X = []
y = []

for i in range(MAX_LAG, len(measurements)):

    history = list(measurements[:i])

    features = make_features(history, i)

    X.append(list(features.values()))

    y.append(measurements[i])


X = np.array(X)
y = np.array(y)

# =====================================================
# 6. TRAIN THE MODEL
# =====================================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

print("\nModel training completed.")

# =====================================================
# 7. PREDICT THE NEXT SEVEN DAYS
# =====================================================

history = list(measurements)

forecast_values = []

total_forecast_samples = (
    FORECAST_DAYS * 24 * 60
    // SAMPLE_INTERVAL_MIN
)

for step in range(total_forecast_samples):

    current_index = len(history)

    features = make_features(
        history,
        current_index
    )

    input_data = np.array(
        list(features.values())
    ).reshape(1, -1)

    prediction = model.predict(input_data)[0]

    prediction = np.clip(
        prediction,
        0,
        TANK_CAPACITY
    )

    forecast_values.append(prediction)

    # Use this prediction for the next prediction.
    history.append(prediction)


# =====================================================
# 8. CREATE FORECAST DATAFRAME
# =====================================================

forecast_dates = pd.date_range(
    start=dates[-1] + pd.Timedelta(minutes=15),
    periods=total_forecast_samples,
    freq="15min"
)

forecast = pd.DataFrame({

    "Time": forecast_dates,

    "Predicted_Level": forecast_values

})

forecast["Day"] = (
    forecast["Time"].dt.dayofyear
    - forecast["Time"].dt.dayofyear.iloc[0]
    + 1
)

forecast.to_csv(
    "seven_day_prediction.csv",
    index=False
)

print("\nSeven-day prediction completed.")
print(forecast.head())

# =====================================================
# 9. GRAPH: SEVEN INDIVIDUAL DAYS
# =====================================================

fig, axes = plt.subplots(
    7,
    1,
    figsize=(18, 22)
)

for day in range(1, 8):

    daily_data = forecast[
        forecast["Day"] == day
    ]

    axes[day - 1].bar(
        range(len(daily_data)),
        daily_data["Predicted_Level"]
    )

    axes[day - 1].set_title(
        f"Day {day} - Predicted Water Level"
    )

    axes[day - 1].set_ylabel("Level (cm)")

    axes[day - 1].set_ylim(
        0,
        TANK_CAPACITY + 10
    )

    axes[day - 1].set_xticks(
        range(0, 96, 4)
    )

    axes[day - 1].set_xticklabels(
        [
            f"{hour:02d}:00"
            for hour in range(0, 24)
        ],
        rotation=45
    )

    axes[day - 1].grid(
        axis="y",
        alpha=0.3
    )

axes[-1].set_xlabel(
    "Time of day (15-minute intervals)"
)

plt.tight_layout()

plt.savefig(
    "seven_day_detailed_prediction.png",
    dpi=150
)

plt.show()

# =====================================================
# 10. GRAPH: DAILY AVERAGE FOR SEVEN DAYS
# =====================================================

daily_average = forecast.groupby("Day")[
    "Predicted_Level"
].mean()

plt.figure(figsize=(10, 5))

plt.bar(
    daily_average.index,
    daily_average.values
)

plt.title("Seven-Day Average Predicted Water Level")

plt.xlabel("Forecast Day")
plt.ylabel("Average Water Level (cm)")

plt.xticks(range(1, 8))

plt.ylim(
    0,
    TANK_CAPACITY + 10
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "seven_day_average_prediction.png",
    dpi=150
)

plt.show()

print("\nAll graphs and CSV files generated successfully.")