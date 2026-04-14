import pandas as pd
import numpy as np

def apply_audit_rules(df):
    """
    Applies rule-based audit checks to the dataset.
    Creates a column with a list of reasons if a transaction is suspicious.
    """
    print("Running audit rules...")
    
    # Initialize lists to store reasons and flags
    audit_reasons = []
    is_flagged = []
    
    for idx, row in df.iterrows():
        reasons = []
        
        # Rule 1: High Amount Flag
        if row['amount'] > 200000:
            reasons.append("High amount (>200,000)")
            
        # Rule 2: Balance doesn't add up (sending more than they had originally)
        if row['amount'] > row['oldbalanceOrg']:
            reasons.append("Amount exceeds original balance")
            
        # Store the reasons as a comma-separated string
        audit_reasons.append(", ".join(reasons))
        
        # If there's at least one reason, we flag it (1), else safe (0)
        is_flagged.append(1 if len(reasons) > 0 else 0)
        
    df['audit_reasons'] = audit_reasons
    df['rule_flagged'] = is_flagged
    
    # Rule 3: Duplicate transactions (same sender, same amount)
    # We find duplicates based on 'nameOrig' and 'amount'
    duplicates = df[df.duplicated(subset=['nameOrig', 'amount'], keep=False)]
    for idx in duplicates.index:
        current_reasons = df.at[idx, 'audit_reasons']
        new_reason = "Duplicate sender & amount"
        
        if current_reasons:
            df.at[idx, 'audit_reasons'] = current_reasons + ", " + new_reason
        else:
            df.at[idx, 'audit_reasons'] = new_reason
            
        df.at[idx, 'rule_flagged'] = 1

    print("Audit checks completed.")
    return df

def check_benfords_law(df, column_name='amount'):
    """
    Calculates the first digit frequency of a column to compare against Benford's Law.
    Benford's Law expects '1' to appear ~30.1% of the time, '2' ~17.6%, etc.
    """
    print(f"Applying Benford's Law check on {column_name}...")
    
    # Extract the first digit of every valid number
    first_digits = df[column_name].astype(str).str.extract(r'([1-9])')
    first_digits = first_digits.dropna()[0].astype(int)
    
    # Calculate actual percentage of each digit
    counts = first_digits.value_counts(normalize=True).sort_index() * 100
    
    # Calculate the expected percentage according to Benford's Law
    expected = [np.log10(1 + 1/d) * 100 for d in range(1, 10)]
    
    # Create a nice dataframe to be used for plotting later
    benford_df = pd.DataFrame({
        'Digit': range(1, 10),
        'Actual_%': [counts.get(i, 0) for i in range(1, 10)],
        'Expected_%': expected
    })
    
    return benford_df
