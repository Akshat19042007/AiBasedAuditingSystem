import pandas as pd
import numpy as np
import random

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

n_rows = 50
types = ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN']

data = {
    'step': np.random.randint(1, 10, n_rows),
    'type': np.random.choice(types, n_rows),
    'amount': np.round(np.random.uniform(10, 500000, n_rows), 2),
    'nameOrig': ['C' + str(i) for i in np.random.randint(1000, 9999, n_rows)],
    'oldbalanceOrg': np.round(np.random.uniform(0, 1000000, n_rows), 2),
    'nameDest': ['M' + str(i) for i in np.random.randint(1000, 9999, n_rows)],
    'oldbalanceDest': np.round(np.random.uniform(0, 2000000, n_rows), 2),
    'isFraud': np.random.choice([0, 1], n_rows, p=[0.9, 0.1])
}

# Calculated fields for consistency
df = pd.DataFrame(data)

# Let's try to make balance diffs make generic sense
df['newbalanceOrig'] = df['oldbalanceOrg'] - df['amount']
df.loc[df['newbalanceOrig'] < 0, 'newbalanceOrig'] = 0.0

df['newbalanceDest'] = df['oldbalanceDest'] + df['amount']

# Reorder
df = df[['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig', 
         'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud']]

df.to_csv('sample_data.csv', index=False)
print("sample_data.csv generated.")
