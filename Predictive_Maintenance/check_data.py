
import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/ai4i2020.csv")

# Display dataset information
print("\n===== DATASET LOADED SUCCESSFULLY =====")

print("\nFirst 5 Records:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nDataset Information:")
print(data.info())

print("\nMachine Failure Count:")
print(data["Machine failure"].value_counts())
