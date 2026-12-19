
"""
Water-level prediction verification script.

Uses the existing water_level_model.pkl. It does NOT retrain the model.
The pickle is expected to contain:
    model
    minimum_level
    maximum_level
    average_daily_maximum
    minimum_daily_average
    features

Input CSV:
    Time
    one sensor-value column (for example: "value {...}")

Sensor-value rules:
    998       -> 0.998 metres (bare values >= 100 are treated as mm)
    998 mm    -> 0.998 metres
    1.4       -> 1.400 metres
    1.4 m     -> 1.400 metres
    exactly 4.5 (with or without m) -> anomaly; use prediction instead

Timeline:
    A continuous 15-minute timeline is anchored to the first source
    timestamp. Original source timestamps are retained in a separate column.
    Each source reading is assigned to its nearest 15-minute slot within
    MATCH_TOLERANCE_MINUTES.
"""

from pathlib import Path
from collections import deque
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. PATHS AND USER PARAMETERS
# ============================================================

BASE_DIR = Path.home() / "work" / "waterPrediction"

MODEL_FILE = BASE_DIR / "water_level_model.pkl"

# Preferred input filename. If it does not exist, the script tries
# the other known filename and then searches for a suitable CSV.
PREFERRED_INPUT_CSV = BASE_DIR / "oct_test_data.csv"
ALTERNATE_INPUT_CSV = BASE_DIR / "-data-2026-12-18 14_26_05(1).csv"

OUTPUT_CSV = BASE_DIR / "water_level_predictions.csv"
OUTPUT_EXCEL = BASE_DIR / "water_level_predictions.xlsx"

# Original model sampling interval and feature settings.
INTERVAL_MINUTES = 15
INTERVAL_HOURS = INTERVAL_MINUTES / 60.0
HISTORY_LENGTH = 5

# A source reading can be assigned to the nearest generated interval
# if it is within this tolerance.
MATCH_TOLERANCE_MINUTES = 7.0

# Sensor-value interpretation.
ANOMALY_VALUE = 4.5
ANOMALY_TOLERANCE = 1e-9
BARE_INTEGER_MM_THRESHOLD = 100.0

# Output precision. Rounding is applied only to output, never to model input.
OUTPUT_DECIMALS = 3

# Keep predictions inside the trained model's recorded level limits.
USE_TRAINED_LEVEL_LIMITS = False

# ============================================================
# 2. SELECT INPUT FILE
# ============================================================

def choose_input_file():
    if PREFERRED_INPUT_CSV.exists():
        return PREFERRED_INPUT_CSV

    if ALTERNATE_INPUT_CSV.exists():
        return ALTERNATE_INPUT_CSV

    excluded = {
        OUTPUT_CSV.resolve(),
    }

    candidates = [
        p for p in BASE_DIR.glob("*.csv")
        if p.resolve() not in excluded
        and "prediction" not in p.name.lower()
    ]

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        raise FileNotFoundError(
            "No input CSV found. Put oct_test_data.csv in "
            f"{BASE_DIR}, or edit PREFERRED_INPUT_CSV."
        )

    names = "\n".join(f"  - {p.name}" for p in candidates)
    raise FileNotFoundError(
        "More than one possible input CSV was found. Set "
        "PREFERRED_INPUT_CSV to the required file.\n" + names
    )


INPUT_CSV = choose_input_file()

# ============================================================
# 3. LOAD ALL SAVED MODEL PARAMETERS
# ============================================================

def load_model_and_parameters():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    saved_object = joblib.load(MODEL_FILE)

    if not isinstance(saved_object, dict):
        raise TypeError(
            "water_level_model.pkl is expected to be a dictionary "
            "containing model, minimum_level, maximum_level, "
            "average_daily_maximum, minimum_daily_average and features."
        )

    required_keys = [
        "model",
        "minimum_level",
        "maximum_level",
        "average_daily_maximum",
        "minimum_daily_average",
        "features",
    ]

    missing_keys = [key for key in required_keys if key not in saved_object]
    if missing_keys:
        raise KeyError(
            "The saved model is missing required parameter(s): "
            + ", ".join(missing_keys)
        )

    model = saved_object["model"]
    minimum_level = float(saved_object["minimum_level"])
    maximum_level = float(saved_object["maximum_level"])
    average_daily_maximum = float(saved_object["average_daily_maximum"])
    minimum_daily_average = float(saved_object["minimum_daily_average"])
    features = list(saved_object["features"])

    if model is None:
        raise ValueError("The saved model object is empty.")

    expected_feature_names = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_4",
        "lag_5",
        "previous_rate",
        "hourly_change",
        "hour_sin",
        "hour_cos",
    ]

    if features != expected_feature_names:
        raise ValueError(
            "The feature list stored in the model does not match the "
            "feature-generation logic known for this project.\n"
            f"Saved features: {features}\n"
            f"Expected:       {expected_feature_names}\n"
            "Do not change the feature order without checking the original "
            "training script."
        )

    if minimum_level >= maximum_level:
        raise ValueError(
            f"Invalid saved level limits: {minimum_level} to {maximum_level}"
        )

    return (
        model,
        minimum_level,
        maximum_level,
        average_daily_maximum,
        minimum_daily_average,
        features,
    )


(
    MODEL,
    MINIMUM_LEVEL,
    MAXIMUM_LEVEL,
    AVERAGE_DAILY_MAXIMUM,
    MINIMUM_DAILY_AVERAGE,
    FEATURES,
) = load_model_and_parameters()

# ============================================================
# 4. SENSOR VALUE PARSER AND UNIT CONVERSION
# ============================================================

def parse_sensor_value(raw_value):
    """
    Return (numeric_value_as_received, value_in_metres, is_anomaly).

    Explicit units take priority:
        '998 mm' -> 0.998 m
        '1.4 m'  -> 1.4 m

    If no unit is present:
        absolute value >= 100 -> mm
        otherwise             -> metres

    Exactly 4.5 is treated as an anomaly, not as a 4.5 m reading.
    """

    if pd.isna(raw_value):
        return np.nan, np.nan, False

    text = str(raw_value).strip()

    if text == "":
        return np.nan, np.nan, False

    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    if not match:
        return np.nan, np.nan, False

    number = float(match.group(0))
    lower_text = text.lower()

    is_anomaly = np.isclose(
        number,
        ANOMALY_VALUE,
        atol=ANOMALY_TOLERANCE,
        rtol=0.0,
    )

    if is_anomaly:
        return number, np.nan, True

    if "mm" in lower_text:
        metres = number / 1000.0
    elif re.search(r"\bm\b", lower_text):
        metres = number
    elif abs(number) >= BARE_INTEGER_MM_THRESHOLD:
        metres = number / 1000.0
    else:
        metres = number

    return number, metres, False


# ============================================================
# 5. READ CSV AND IDENTIFY COLUMNS
# ============================================================

def identify_columns(frame):
    time_candidates = ["Time", "Timestamp", "timestamp", "time"]

    time_column = next(
        (name for name in time_candidates if name in frame.columns),
        None,
    )

    if time_column is None:
        raise KeyError(
            "Could not find timestamp column. Expected one of: "
            + ", ".join(time_candidates)
            + f". Found columns: {list(frame.columns)}"
        )

    sensor_candidates = [c for c in frame.columns if c != time_column]

    if len(sensor_candidates) != 1:
        raise ValueError(
            "Expected exactly one sensor-value column besides the timestamp. "
            f"Found: {sensor_candidates}"
        )

    return time_column, sensor_candidates[0]


print("\n============================================================")
print("WATER LEVEL PREDICTION - MODEL VERIFICATION")
print("============================================================")
print(f"Input CSV: {INPUT_CSV}")
print(f"Model:     {MODEL_FILE}")
print("\nSaved model parameters:")
print(f"Minimum level:          {MINIMUM_LEVEL:.6f} m")
print(f"Maximum level:          {MAXIMUM_LEVEL:.6f} m")
print(f"Average daily maximum:  {AVERAGE_DAILY_MAXIMUM:.6f} m")
print(f"Minimum daily average:  {MINIMUM_DAILY_AVERAGE:.6f} m")
print(f"Feature order:          {FEATURES}")
print("\\nEstimator hyperparameters:")
if hasattr(MODEL, "get_params"):
    for parameter_name, parameter_value in MODEL.get_params(deep=True).items():
        print(f"  {parameter_name}: {parameter_value}")
else:
    print("  This estimator does not expose get_params().")
print(f"History length:         {HISTORY_LENGTH}")
print(f"Interval:               {INTERVAL_MINUTES} minutes")
print(f"Interval hours:         {INTERVAL_HOURS}")
print(f"Anomaly value:          {ANOMALY_VALUE}")
print(f"Match tolerance:        {MATCH_TOLERANCE_MINUTES} minutes")

source = pd.read_csv(INPUT_CSV)
TIME_COLUMN, SENSOR_COLUMN = identify_columns(source)

source["Original Sensor Timestamp"] = pd.to_datetime(
    source[TIME_COLUMN],
    errors="coerce",
)

source = source.dropna(subset=["Original Sensor Timestamp"]).copy()
source = source.sort_values("Original Sensor Timestamp").reset_index(drop=True)

if source.empty:
    raise ValueError("No valid timestamps were found in the input CSV.")

# Do not reinterpret timezone-naive timestamps as UTC.
# If timestamps have a timezone, convert to India time and remove timezone.
if source["Original Sensor Timestamp"].dt.tz is not None:
    source["Original Sensor Timestamp"] = (
        source["Original Sensor Timestamp"]
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

parsed = source[SENSOR_COLUMN].apply(parse_sensor_value)

source["Raw Sensor Numeric"] = parsed.apply(lambda x: x[0])
source["Converted Sensor Value"] = parsed.apply(lambda x: x[1])
source["Anomaly Detected"] = parsed.apply(lambda x: x[2])

# Preserve the original sensor text exactly as read.
source["Raw Sensor Value"] = source[SENSOR_COLUMN]

# ============================================================
# 6. BUILD A CONTINUOUS 15-MINUTE TIMELINE
# ============================================================

first_timestamp = source["Original Sensor Timestamp"].iloc[0]
last_timestamp = source["Original Sensor Timestamp"].iloc[-1]

# Anchor the grid to the first timestamp, rather than midnight.
# This preserves a source cadence such as 00:06:20, 00:21:20, etc.
grid_start = first_timestamp.floor("s")
grid_end = last_timestamp.floor("s")

timeline = pd.date_range(
    start=grid_start,
    end=grid_end,
    freq=f"{INTERVAL_MINUTES}min",
)

if len(timeline) == 0:
    raise ValueError("Could not create the 15-minute timeline.")

tolerance = pd.Timedelta(minutes=MATCH_TOLERANCE_MINUTES)

# Assign each original sensor record to the nearest timeline slot.
# The original timestamp is retained separately and is never overwritten.
slot_records = {timestamp: [] for timestamp in timeline}

for _, row in source.iterrows():
    original_time = row["Original Sensor Timestamp"]

    nearest_position = int(
        np.argmin(np.abs((timeline - original_time).asi8))
    )
    nearest_slot = timeline[nearest_position]

    if abs(original_time - nearest_slot) <= tolerance:
        slot_records[nearest_slot].append(row)

rows = []

for slot in timeline:
    candidates = slot_records[slot]

    if candidates:
        # In the rare case that multiple records map to one slot,
        # keep the one closest to the slot and report the collision.
        candidates = sorted(
            candidates,
            key=lambda r: abs(
                r["Original Sensor Timestamp"] - slot
            ),
        )
        selected = candidates[0]

        rows.append({
            "Timestamp": slot,
            "Original Sensor Timestamp": selected["Original Sensor Timestamp"],
            "Raw Sensor Value": selected["Raw Sensor Value"],
            "Actual Sensor Value": selected["Converted Sensor Value"],
            "Anomaly Detected": bool(selected["Anomaly Detected"]),
            "Source Record Count In Slot": len(candidates),
        })
    else:
        rows.append({
            "Timestamp": slot,
            "Original Sensor Timestamp": pd.NaT,
            "Raw Sensor Value": np.nan,
            "Actual Sensor Value": np.nan,
            "Anomaly Detected": False,
            "Source Record Count In Slot": 0,
        })

result = pd.DataFrame(rows)

# ============================================================
# 7. MODEL FEATURE GENERATION - SAME TRAINING PARAMETERS
# ============================================================

def build_model_features(history_values, prediction_timestamp):
    """
    history_values are the five previous 15-minute values in metres.
    lag_1 is newest; lag_5 is oldest.
    """

    if len(history_values) != HISTORY_LENGTH:
        raise ValueError(
            f"Model requires exactly {HISTORY_LENGTH} historical readings."
        )

    lag_1 = float(history_values[-1])
    lag_2 = float(history_values[-2])
    lag_3 = float(history_values[-3])
    lag_4 = float(history_values[-4])
    lag_5 = float(history_values[-5])

    # Original training feature definition:
    # change per hour between the two latest 15-minute readings.
    previous_rate = (
        (lag_1 - lag_2) / INTERVAL_HOURS
    )

    # Change across the five-reading history window.
    hourly_change = lag_1 - lag_5

    hour_decimal = (
        prediction_timestamp.hour
        + prediction_timestamp.minute / 60.0
        + prediction_timestamp.second / 3600.0
    )

    hour_sin = np.sin(
        2.0 * np.pi * hour_decimal / 24.0
    )

    hour_cos = np.cos(
        2.0 * np.pi * hour_decimal / 24.0
    )

    feature_values = {
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "lag_4": lag_4,
        "lag_5": lag_5,
        "previous_rate": previous_rate,
        "hourly_change": hourly_change,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
    }

    # Always use the exact feature order saved with the model.
    return pd.DataFrame(
        [[feature_values[name] for name in FEATURES]],
        columns=FEATURES,
    )


def predict_next(history_values, prediction_timestamp):
    if len(history_values) < HISTORY_LENGTH:
        return np.nan

    feature_frame = build_model_features(
        history_values,
        prediction_timestamp,
    )

    prediction = float(MODEL.predict(feature_frame)[0])

    if USE_TRAINED_LEVEL_LIMITS:
        prediction = float(
            np.clip(prediction, MINIMUM_LEVEL, MAXIMUM_LEVEL)
        )

    return prediction


# ============================================================
# 8. SEQUENTIAL PREDICTION AND ESTIMATED INPUT VALUE
# ============================================================

history = deque(maxlen=HISTORY_LENGTH)

predictions = []
estimated_values = []
statuses = []
history_before_prediction = []

for row_number, row in result.iterrows():

    timestamp = row["Timestamp"]
    actual_value = row["Actual Sensor Value"]
    anomaly = bool(row["Anomaly Detected"])

    # Save the history used to predict this row for auditability.
    history_before_prediction.append(
        list(history)
    )

    # Prediction is calculated BEFORE the current actual reading
    # is added to history. This prevents target leakage.
    predicted_value = predict_next(history, timestamp)

    if anomaly:
        # 4.5 is not an actual measurement. Use the prediction
        # for this slot; if model history is not yet sufficient,
        # carry forward the most recent value already in history.
        if not pd.isna(predicted_value):
            estimated_value = predicted_value
            status = "Anomaly - previous prediction used"
        elif history:
            estimated_value = float(history[-1])
            status = "Anomaly - previous estimate carried forward"
        else:
            estimated_value = np.nan
            status = "Anomaly - insufficient history"

    elif pd.isna(actual_value):
        # Missing slot: use current prediction. If prediction cannot
        # yet be generated, carry the last known estimate forward.
        if not pd.isna(predicted_value):
            estimated_value = predicted_value
            status = "Missing - prediction used"
        elif history:
            estimated_value = float(history[-1])
            status = "Missing - previous estimate carried forward"
        else:
            estimated_value = np.nan
            status = "Missing - insufficient history"

    else:
        # Valid sensor measurement: use it for the next prediction.
        estimated_value = float(actual_value)
        status = "Actual reading used"

    predictions.append(predicted_value)
    estimated_values.append(estimated_value)
    statuses.append(status)

    # The Estimated Value column is exactly what is appended to
    # history and therefore what the next prediction will use.
    if not pd.isna(estimated_value):
        history.append(float(estimated_value))


result["Predicted Sensor Value"] = predictions
result["Estimated Value"] = estimated_values
result["Prediction Status"] = statuses

# Include the five inputs used for each prediction.
for lag_number in range(1, HISTORY_LENGTH + 1):
    column_values = []
    for hist in history_before_prediction:
        if len(hist) == HISTORY_LENGTH:
            column_values.append(hist[-lag_number])
        else:
            column_values.append(np.nan)

    result[f"Model Input lag_{lag_number}"] = column_values

# ============================================================
# 9. ABSOLUTE ERROR AND PERCENTAGE ERROR
# ============================================================

# Error is evaluated only when a real, non-anomalous actual value
# and a model prediction are both available.
valid_actual_prediction = (
    result["Actual Sensor Value"].notna()
    & result["Predicted Sensor Value"].notna()
    & (~result["Anomaly Detected"])
)

result["Absolute Error"] = np.nan
result["Percentage Error"] = np.nan

result.loc[valid_actual_prediction, "Absolute Error"] = (
    result.loc[valid_actual_prediction, "Actual Sensor Value"]
    - result.loc[valid_actual_prediction, "Predicted Sensor Value"]
).abs()

# Percentage error is undefined for an actual value of zero.
valid_percentage = (
    valid_actual_prediction
    & (result["Actual Sensor Value"].abs() > 0)
)

result.loc[valid_percentage, "Percentage Error"] = (
    result.loc[valid_percentage, "Absolute Error"]
    / result.loc[valid_percentage, "Actual Sensor Value"].abs()
) * 100.0

# ============================================================
# 10. MODEL PERFORMANCE SUMMARY
# ============================================================

absolute_error_rows = result.loc[
    valid_actual_prediction, "Absolute Error"
].dropna()

percentage_error_rows = result.loc[
    valid_percentage, "Percentage Error"
].dropna()

if len(absolute_error_rows):
    mae = float(absolute_error_rows.mean())
    rmse = float(np.sqrt(np.mean(absolute_error_rows ** 2)))
else:
    mae = np.nan
    rmse = np.nan

if len(percentage_error_rows):
    mape = float(percentage_error_rows.mean())
else:
    mape = np.nan

# R-squared is calculated only when at least two valid rows exist
# and the actual values have non-zero variance.
if int(valid_actual_prediction.sum()) >= 2:
    actual_for_r2 = result.loc[
        valid_actual_prediction, "Actual Sensor Value"
    ].to_numpy(dtype=float)

    predicted_for_r2 = result.loc[
        valid_actual_prediction, "Predicted Sensor Value"
    ].to_numpy(dtype=float)

    denominator = np.sum(
        (actual_for_r2 - np.mean(actual_for_r2)) ** 2
    )

    if denominator > 0:
        r2 = float(
            1.0
            - np.sum((actual_for_r2 - predicted_for_r2) ** 2)
            / denominator
        )
    else:
        r2 = np.nan
else:
    r2 = np.nan

print("\n============================================================")
print("PREDICTION PERFORMANCE")
print("============================================================")
print(f"Timeline rows:                  {len(result)}")
print(f"Actual valid prediction rows:    {int(valid_actual_prediction.sum())}")
print(f"Percentage-error rows:           {int(valid_percentage.sum())}")
print(f"Missing slots:                   {int(result['Raw Sensor Value'].isna().sum())}")
print(f"Anomaly slots:                   {int(result['Anomaly Detected'].sum())}")
print(f"MAE:                             {mae:.6f} m" if not np.isnan(mae) else "MAE: N/A")
print(f"RMSE:                            {rmse:.6f} m" if not np.isnan(rmse) else "RMSE: N/A")
print(f"MAPE:                            {mape:.3f}%" if not np.isnan(mape) else "MAPE: N/A")
print(f"R-squared:                       {r2:.6f}" if not np.isnan(r2) else "R-squared: N/A")

# ============================================================
# 11. FINAL COLUMN ORDER AND ROUNDING
# ============================================================

ordered_columns = [
    "Timestamp",
    "Original Sensor Timestamp",
    "Raw Sensor Value",
    "Actual Sensor Value",
    "Anomaly Detected",
    "Predicted Sensor Value",
    "Estimated Value",
    "Absolute Error",
    "Percentage Error",
    "Prediction Status",
    "Source Record Count In Slot",
    "Model Input lag_1",
    "Model Input lag_2",
    "Model Input lag_3",
    "Model Input lag_4",
    "Model Input lag_5",
]

result = result[ordered_columns].copy()

# Keep full precision internally; round only the final displayed/exported data.
numeric_output_columns = [
    "Actual Sensor Value",
    "Predicted Sensor Value",
    "Estimated Value",
    "Absolute Error",
    "Percentage Error",
    "Model Input lag_1",
    "Model Input lag_2",
    "Model Input lag_3",
    "Model Input lag_4",
    "Model Input lag_5",
]

for column in numeric_output_columns:
    result[column] = result[column].round(OUTPUT_DECIMALS)

# ============================================================
# 12. SAVE CSV
# ============================================================

result.to_csv(
    OUTPUT_CSV,
    index=False,
    na_rep="",
)

print(f"\nCSV saved: {OUTPUT_CSV}")

# ============================================================
# 13. CREATE COLOUR-CODED EXCEL
# ============================================================

result.to_excel(
    OUTPUT_EXCEL,
    index=False,
    na_rep="",
)

workbook = load_workbook(OUTPUT_EXCEL)
worksheet = workbook.active
worksheet.freeze_panes = "A2"
worksheet.auto_filter.ref = worksheet.dimensions

header_fill = PatternFill(
    fill_type="solid",
    fgColor="1F4E78",
)

header_font = Font(
    bold=True,
    color="FFFFFF",
)

actual_fill = PatternFill(
    fill_type="solid",
    fgColor="E2F0D9",
)

missing_fill = PatternFill(
    fill_type="solid",
    fgColor="FFF2CC",
)

anomaly_fill = PatternFill(
    fill_type="solid",
    fgColor="FCE4D6",
)

insufficient_fill = PatternFill(
    fill_type="solid",
    fgColor="E7E6E6",
)

prediction_font = Font(
    color="0000FF",
)

estimated_font = Font(
    bold=True,
    color="7030A0",
)

error_font = Font(
    color="C00000",
)

# Header formatting
for cell in worksheet[1]:
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(
        horizontal="center",
        vertical="center",
        wrap_text=True,
    )

column_index = {
    cell.value: cell.column
    for cell in worksheet[1]
}

status_col = column_index["Prediction Status"]
prediction_col = column_index["Predicted Sensor Value"]
estimated_col = column_index["Estimated Value"]
percentage_col = column_index["Percentage Error"]

for excel_row in range(2, worksheet.max_row + 1):

    status = worksheet.cell(
        row=excel_row,
        column=status_col,
    ).value or ""

    if "Anomaly" in status:
        row_fill = anomaly_fill
    elif "Missing" in status:
        row_fill = missing_fill
    elif "insufficient" in status.lower():
        row_fill = insufficient_fill
    else:
        row_fill = actual_fill

    for excel_col in range(1, worksheet.max_column + 1):
        worksheet.cell(
            row=excel_row,
            column=excel_col,
        ).fill = row_fill

    worksheet.cell(
        row=excel_row,
        column=prediction_col,
    ).font = prediction_font

    worksheet.cell(
        row=excel_row,
        column=estimated_col,
    ).font = estimated_font

    worksheet.cell(
        row=excel_row,
        column=percentage_col,
    ).font = error_font
    worksheet.cell(
        row=excel_row,
        column=percentage_col,
    ).number_format = '0.000"%"'

# Set readable widths.
for col_cells in worksheet.columns:
    col_letter = get_column_letter(col_cells[0].column)
    header = str(col_cells[0].value or "")
    max_content = max(
        (len(str(cell.value)) for cell in col_cells if cell.value is not None),
        default=0,
    )
    worksheet.column_dimensions[col_letter].width = min(
        max(14, len(header) + 2, max_content + 2),
        34,
    )

worksheet.row_dimensions[1].height = 34

# Save the workbook, not the worksheet.
workbook.save(OUTPUT_EXCEL)

print(f"Excel saved: {OUTPUT_EXCEL}")

print("\n============================================================")
print("PROCESS COMPLETED")
print("============================================================")
print("Estimated Value is the exact value appended to the model's")
print("five-reading history for the NEXT prediction.")
print("Percentage Error is blank for zero actual readings, missing")
print("readings, anomalies, and rows without a prediction.")
print("\nOutput files:")
print(f"  {OUTPUT_CSV}")
print(f"  {OUTPUT_EXCEL}")