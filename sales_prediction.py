
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# Load dataset
df = pd.read_csv('/content/Superstore_Project/cleaned_superstore.csv')

# Fix Date Format
df['Order Date'] = pd.to_datetime(
    df['Order Date'],
    format='mixed',
    dayfirst=True
)

# Monthly Sales
df['Month'] = df['Order Date'].dt.to_period('M')

monthly_sales = df.groupby('Month')['Sales'].sum().reset_index()

# Prepare Data
monthly_sales['Month_Number'] = np.arange(len(monthly_sales))

X = monthly_sales[['Month_Number']]
y = monthly_sales['Sales']

# Train Model
model = LinearRegression()
model.fit(X, y)

# Predict Next 6 Months
future_months = np.arange(
    len(monthly_sales),
    len(monthly_sales) + 6
).reshape(-1, 1)

predictions = model.predict(future_months)

# Future Dates
future_dates = pd.date_range(
    start=monthly_sales['Month'].iloc[-1].to_timestamp()
          + pd.offsets.MonthBegin(1),
    periods=6,
    freq='MS'
)

# Save Prediction
result = pd.DataFrame({
    'Month': future_dates,
    'Predicted_Sales': predictions
})

result.to_csv(
    '/content/Superstore_Project/future_sales_prediction.csv',
    index=False
)

# Visualization
plt.figure(figsize=(10, 5))

plt.plot(monthly_sales['Month'].astype(str), y,
         label='Actual Sales')

plt.plot(future_dates.astype(str), predictions,
         label='Predicted Sales')

plt.title('Future Sales Prediction')
plt.xlabel('Month')
plt.ylabel('Sales')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig(
    '/content/Superstore_Project/future_sales_prediction.png'
)

plt.show()

print("Sales Prediction Completed Successfully!")
print(result)
