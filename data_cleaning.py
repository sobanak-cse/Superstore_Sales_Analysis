
import pandas as pd

# Load dataset
df = pd.read_csv('/content/Sample_Superstore.csv')

# Remove duplicates
df = df.drop_duplicates()

# Remove missing values
df = df.dropna()

# Save cleaned dataset
df.to_csv('/content/Superstore_Project/cleaned_superstore.csv', index=False)

print("Data Cleaning Completed Successfully!")
print("Total Records:", len(df))
print(df.head())
