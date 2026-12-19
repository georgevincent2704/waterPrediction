
import pandas as pd
import numpy as np

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib

# -----------------------------------------
# 1. LOAD DATASET
# -----------------------------------------

file_path = "tank_15min_charge_discharge.ods"

df = pd.read_excel(
    file_path,
    sheet_name="15-Min Rates",
    engine="odf"
)

# Use only records marked as OK
df = df[df["Data quality"] == "OK"].copy()


# -----------------------------------------
# 2. EXTRACT WATER LEVELS
# -----------------------------------------

start = df[[
    "Slot start time",
    "Level at start (m)"
]].copy()

start.columns = ["time", "level"]

end = df[[
    "Slot start time",
    "Level at end (m)"
]].copy()

end["Slot start time"] += pd.Timedelta(minutes=15)

end.columns = ["time", "level"]

# Combine start and end boundary readings
data = pd.concat([start, end])

data = data.dropna()
data = data.sort_values("time")

# Remove duplicate timestamps
data = data.groupby("time", as_index=False)["level"].mean()


# -----------------------------------------
# 3. CREATE CONTINUOUS 15-MINUTE SEQUENCES
# -----------------------------------------

data["gap"] = data["time"].diff()

data["segment"] = (
    data["gap"] != pd.Timedelta(minutes=15)
).cumsum()


# -----------------------------------------
# 4. FEATURE ENGINEERING
# -----------------------------------------

features = []

for _, group in data.groupby("segment"):

    group = group.reset_index(drop=True)

    # Five previous readings are required
    for i in range(5, len(group)):

        current_time = group.loc[i, "time"]

        previous = group.loc[i-5:i-1, "level"].values

        # Previous readings
        lag_1 = previous[4]
        lag_2 = previous[3]
        lag_3 = previous[2]
        lag_4 = previous[1]
        lag_5 = previous[0]

        # Latest rate of change in metres/hour
        previous_rate = (lag_1 - lag_2) / 0.25

        # Water-level change over previous 60 minutes
        hourly_change = lag_1 - lag_5

        # Time-of-day features
        hour = (
            current_time.hour +
            current_time.minute / 60
        )

        row = {

            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_3": lag_3,
            "lag_4": lag_4,
            "lag_5": lag_5,

            "previous_rate": previous_rate,

            "hourly_change": hourly_change,

            "hour_sin": np.sin(
                2 * np.pi * hour / 24
            ),

            "hour_cos": np.cos(
                2 * np.pi * hour / 24
            ),

            "target": group.loc[i, "level"],

            "time": current_time
        }

        features.append(row)


dataset = pd.DataFrame(features)


# -----------------------------------------
# 5. PREPARE INPUT AND OUTPUT
# -----------------------------------------

X = dataset.drop(
    columns=["target", "time"]
)

y = dataset["target"]


# Chronological train/test split
split = int(len(dataset) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

train_times = dataset["time"].iloc[:split]


# -----------------------------------------
# 6. CALCULATE WATER-LEVEL LIMITS
# -----------------------------------------

# Use training data only to avoid test-data leakage
training_data = pd.DataFrame({
    "time": train_times,
    "level": y_train.values
})

# Maximum observed training level
maximum_level = training_data["level"].max()

# Minimum observed training level
minimum_level = training_data["level"].min()

# Calculate daily maximum levels
daily_maximum = (
    training_data
    .set_index("time")["level"]
    .resample("D")
    .max()
    .dropna()
)

# Average of daily maximum levels
average_daily_maximum = daily_maximum.mean()

# Calculate daily average levels
daily_average = (
    training_data
    .set_index("time")["level"]
    .resample("D")
    .mean()
    .dropna()
)

# Minimum daily average level
minimum_daily_average = daily_average.min()


print("\nWATER LEVEL STATISTICS")
print("------------------------------")

print(
    "Maximum observed level:",
    round(maximum_level, 4), "m"
)

print(
    "Minimum observed level:",
    round(minimum_level, 4), "m"
)

print(
    "Average daily maximum level:",
    round(average_daily_maximum, 4), "m"
)

print(
    "Minimum daily average level:",
    round(minimum_daily_average, 4), "m"
)


# -----------------------------------------
# 7. TRAIN MODEL
# -----------------------------------------

model = make_pipeline(

    StandardScaler(),

    Ridge(alpha=1.0)

)

model.fit(X_train, y_train)


# -----------------------------------------
# 8. PREDICTION
# -----------------------------------------

raw_predictions = model.predict(X_test)

# Constrain predictions to the observed training range
predictions = np.clip(
    raw_predictions,
    minimum_level,
    maximum_level
)


# -----------------------------------------
# 9. EVALUATION
# -----------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)


print("\nMODEL PERFORMANCE")
print("------------------------------")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("MAE:", round(mae, 4), "metres")
print("RMSE:", round(rmse, 4), "metres")
print("R2 Score:", round(r2, 4))


# -----------------------------------------
# 10. SAVE MODEL AND LIMITS
# -----------------------------------------

model_information = {

    "model": model,

    "minimum_level": minimum_level,

    "maximum_level": maximum_level,

    "average_daily_maximum": average_daily_maximum,

    "minimum_daily_average": minimum_daily_average,

    "features": list(X.columns)

}

joblib.dump(
    model_information,
    "water_level_model.pkl"
)

print("\nModel and water-level limits saved successfully!")

