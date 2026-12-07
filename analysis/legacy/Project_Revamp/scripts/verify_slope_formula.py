
import numpy as np
from scipy.stats import linregress

# Case 1: Archive Data (what user implies is correct/legacy)
y_old = [80, 70, 70, 70, 70]
x = [1, 2, 3, 4, 5]

slope_poly_old, _ = np.polyfit(x, y_old, 1)
slope_lin_old, _, _, _, _ = linregress(x, y_old)

print("--- Archive Data [80, 70, 70, 70, 70] ---")
print(f"Polyfit Slope: {slope_poly_old}")
print(f"Linregress Slope: {slope_lin_old}")

# Case 2: My "Corrected" Data (from Row 18)
y_new = [80, 80, 70, 70, 70]

slope_poly_new, _ = np.polyfit(x, y_new, 1)
slope_lin_new, _, _, _, _ = linregress(x, y_new)

print("\n--- Row 18 Included Data [80, 80, 70, 70, 70] ---")
print(f"Polyfit Slope: {slope_poly_new}")
print(f"Linregress Slope: {slope_lin_new}")
