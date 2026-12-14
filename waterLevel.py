import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Generate time values
time = np.arange(0, 301, 1)

# Generate ideal water-level readings
actual_level = 20 + (0.2 * time)

# Generate random sensor noise
noise = np.random.normal(0, 0.3, len(time))

# Add noise to the actual readings
measured_level = actual_level + noise

# Create dataset
data = pd.DataFrame({
    "Time": time,
    "Actual_Level": actual_level,
    "Measured_Level": measured_level
})

# Display first 10 readings
print(data.head(10))

# Plot both readings
plt.plot(time, actual_level, label="Actual Water Level")
plt.plot(time, measured_level, label="Radar Measurement")

plt.xlabel("Time (seconds)")
plt.ylabel("Water Level (cm)")
plt.title("Water Level with Sensor Noise")

plt.legend()
plt.grid()
plt.show()