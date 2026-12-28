
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv('/content/Superstore_Project/cleaned_superstore.csv')

# Calculate total sales
total_sales = df['Sales'].sum()

# Category-wise sales
category_sales = df.groupby('Category')['Sales'].sum()

print("SUPERSTORE SALES ANALYSIS")
print("-------------------------")
print("Total Sales:", round(total_sales, 2))

print("\nCategory Wise Sales:")
print(category_sales)

# Create bar chart
category_sales.plot(kind='bar', title='Category Wise Sales')

plt.xlabel('Category')
plt.ylabel('Total Sales')
plt.tight_layout()

plt.savefig('/content/Superstore_Project/category_sales.png')

plt.show()

print("Sales Analysis Completed Successfully!")
