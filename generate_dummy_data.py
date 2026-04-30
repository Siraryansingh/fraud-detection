import pandas as pd
import numpy as np

# Generate 1000 legit and 10 fraud transactions to simulate class imbalance
n_legit = 1000
n_fraud = 15

data = []
for i in range(1, 29):
    data.append(np.random.normal(0, 1, n_legit + n_fraud))

df = pd.DataFrame(np.array(data).T, columns=[f'V{i}' for i in range(1, 29)])
df['Time'] = np.linspace(0, 24*3600, n_legit + n_fraud)
df['Amount'] = np.random.exponential(50, n_legit + n_fraud)
df['Class'] = [0] * n_legit + [1] * n_fraud

# Randomly shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv('creditcard.csv', index=False)
print("Generated dummy creditcard.csv with", len(df), "rows.")
