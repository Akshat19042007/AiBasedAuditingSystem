import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Loads data from a CSV file into a pandas DataFrame.
    Returns the DataFrame.
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {file_path}")
        return df
    except Exception as e:
        print("Error loading file:", e)
        return None

def preprocess_data(df):
    """
    Cleans the data and creates simplified features for our ML models.
    """
    # 1. Handle missing values
    # We will simply drop rows with missing values to keep it simple
    df = df.dropna().copy()
    
    # 2. Feature Engineering
    # Calculate the difference in balances for the origin account
    df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    
    # Calculate the difference in balances for the destination account
    df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
    
    # Flag large transactions (amount > 200,000)
    # We use astype(int) to convert True/False to 1/0
    df['is_large_transaction'] = (df['amount'] > 200000).astype(int)

    # 3. Categorical Encoding
    # Convert 'type' string column to numerical codes so ML models can understand it
    # First we convert it to categorical type, then grab the integer codes
    if 'type' in df.columns:
        df['transaction_type_code'] = df['type'].astype('category').cat.codes

    print("Data preprocessing completed.")
    return df
