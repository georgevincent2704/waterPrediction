
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# 1. LOAD TRAINED MODEL
# ==================================================

model_data = joblib.load("water_level_model.pkl")

model = model_data["model"]

print("\n======================================")
print(" WATER LEVEL MODEL - TESTING")
print("======================================")

print("Trained model loaded successfully!")

print(f"Minimum training level: {model_data['minimum_level']:.4f} m")
print(f"Maximum training level: {model_data['maximum_level']:.4f} m")


# ==================================================
# 2. FEATURE NAMES FROM TRAINED MODEL
# ==================================================

feature_names = model_data["features"]

print("\nFeatures loaded:", feature_names)


# ==================================================
# 3. STORAGE
# ==================================================

actual_values = []
predicted_values = []


# ==================================================
# 4. MANUAL TESTING LOOP
# ==================================================

while True:

    print("\n--------------------------------------")
    print(" ENTER TEST DATA")
    print("--------------------------------------")

    # INPUT TIME

    time_input = input(
        "\nEnter prediction time (HH:MM): "
    ).strip()

    try:
        hour, minute = map(int, time_input.split(":"))

        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError

    except ValueError:
        print("Invalid time! Enter in HH:MM format.")
        continue

    # INPUT PREVIOUS FIVE READINGS

    try:
        print("\nEnter previous five water-level readings (metres):")

        lag_1 = float(input("Reading 1 (15 minutes ago): "))
        lag_2 = float(input("Reading 2 (30 minutes ago): "))
        lag_3 = float(input("Reading 3 (45 minutes ago): "))
        lag_4 = float(input("Reading 4 (60 minutes ago): "))
        lag_5 = float(input("Reading 5 (75 minutes ago): "))

    except ValueError:
        print("Invalid reading! Enter numerical values.")
        continue

    # ==================================================
    # 5. FEATURE CALCULATION
    # ==================================================

    previous_rate = (lag_1 - lag_2) / 0.25

    hourly_change = lag_1 - lag_5

    decimal_hour = hour + minute / 60

    hour_sin = np.sin(2 * np.pi * decimal_hour / 24)

    hour_cos = np.cos(2 * np.pi * decimal_hour / 24)

    features = pd.DataFrame([{
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "lag_4": lag_4,
        "lag_5": lag_5,
        "previous_rate": previous_rate,
        "hourly_change": hourly_change,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos
    }])

    features = features[feature_names]

    # ==================================================
    # 6. PREDICTION
    # ==================================================

    prediction = model.predict(features)[0]

    # Apply historical training limits

    prediction = np.clip(
        prediction,
        model_data["minimum_level"],
        model_data["maximum_level"]
    )

    # ==================================================
    # 7. DISPLAY PREDICTION
    # ==================================================

    print("\n======================================")
    print(" PREDICTION RESULT")
    print("======================================")

    print(f"Prediction time: {hour:02d}:{minute:02d}")

    print(f"Predicted water level: {prediction:.4f} metres")

    # ==================================================
    # 8. ACTUAL VALUE FOR VERIFICATION
    # ==================================================

    try:
        actual = float(
            input("\nEnter actual water level (metres): ")
        )

    except ValueError:
        print("Invalid actual reading. Test skipped.")
        continue

    error = abs(actual - prediction)

    print("\n--------------------------------------")
    print(" VERIFICATION RESULT")
    print("--------------------------------------")

    print(f"Actual level:    {actual:.4f} m")
    print(f"Predicted level: {prediction:.4f} m")
    print(f"Absolute error:  {error:.4f} m")

    actual_values.append(actual)
    predicted_values.append(prediction)

    # ==================================================
    # 9. CONTINUE TESTING
    # ==================================================

    choice = input("\nTest another reading? (y/n): ").strip().lower()

    if choice != "y":
        break


# ==================================================
# 10. FINAL PERFORMANCE
# ==================================================

if len(actual_values) > 0:

    actual_values = np.array(actual_values)
    predicted_values = np.array(predicted_values)

    mae = mean_absolute_error(actual_values, predicted_values)

    rmse = np.sqrt(
        mean_squared_error(actual_values, predicted_values)
    )

    print("\n======================================")
    print(" FINAL MODEL PERFORMANCE")
    print("======================================")

    print(f"Total test samples: {len(actual_values)}")

    print(f"MAE:  {mae:.4f} metres")
    print(f"RMSE: {rmse:.4f} metres")

    if len(actual_values) >= 2:

        r2 = r2_score(actual_values, predicted_values)

        print(f"R2:   {r2:.4f}")

    else:
        print("R2: Not available (need at least 2 samples)")

    print("\nTesting completed successfully!")
