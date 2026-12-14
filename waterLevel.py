import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Generate time values from 0 to 30 seconds
time = np.arange(0, 31, 1)

# Simulate water level during tank filling
water_level = 20 + time

# Create a dataset
data = pd.DataFrame({
    "Time (seconds)": time,
    "Water Level (cm)": water_level
})

# Display the first 10 readings
print(data.head(10))

# Plot the water level
plt.plot(time, water_level)

plt.xlabel("Time (seconds)")
plt.ylabel("Water Level (cm)")
plt.title("Tank Water Level During Filling")

plt.grid()
plt.show()