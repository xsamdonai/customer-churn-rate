import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate 5000 dummy telco customers
num_records = 5000

# Base fields
customer_ids = [f"{np.random.randint(1000, 9999)}-{''.join(np.random.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}" for _ in range(num_records)]
tenure = np.random.randint(1, 73, size=num_records)
contract_types = np.random.choice(["Month-to-month", "One year", "Two year"], size=num_records, p=[0.55, 0.22, 0.23])
payment_methods = np.random.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], size=num_records, p=[0.35, 0.22, 0.21, 0.22])

# Introduce some logical correlation (shorter tenure / month-to-month -> higher churn)
monthly_charges = np.random.uniform(18.0, 120.0, size=num_records)
total_charges = tenure * monthly_charges + np.random.normal(0, 10, size=num_records) # Add some noise
total_charges = np.maximum(total_charges, monthly_charges) # Total cannot be less than monthly

# Determine Churn probability explicitly linked to features
churn_prob = np.zeros(num_records)

# Base probability
churn_prob += 0.2 

# Month-to-month are much more likely to churn
churn_prob[contract_types == "Month-to-month"] += 0.3
churn_prob[contract_types == "Two year"] -= 0.15

# Lower tenure -> higher churn
churn_prob += np.where(tenure < 12, 0.2, 0)
churn_prob -= np.where(tenure > 60, 0.1, 0)

# Higher monthly charges -> slightly higher churn
churn_prob += np.where(monthly_charges > 80, 0.1, 0)

# Clip probabilities between 0 and 1
churn_prob = np.clip(churn_prob, 0.05, 0.95)

# Generate discrete Churn target based on probability
churn = [np.random.choice(["Yes", "No"], p=[p, 1-p]) for p in churn_prob]

# Construct DataFrame
df = pd.DataFrame({
    "customerID": customer_ids,
    "tenure": tenure,
    "monthly_charges": np.round(monthly_charges, 2),
    "total_charges": np.round(total_charges, 2),
    "contract": contract_types,
    "payment_method": payment_methods,
    "churn": churn
})

# Save to CSV
output_path = "c:/Users/admin/Desktop/Projects/DataScience/customer-churn-prediction/data/telco_churn.csv"
df.to_csv(output_path, index=False)
print(f"Generated {num_records} mock records and saved to {output_path}")
