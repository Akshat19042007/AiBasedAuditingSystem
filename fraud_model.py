import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def train_and_evaluate_models(df):
    """
    Trains an unsupervised Isolation Forest and a supervised Random Forest.
    Returns the dataframe with predictions, and a dictionary of performance metrics.
    """
    print("Training ML Models...")
    
    # List of numeric features we want our models to learn from
    features = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 
                'oldbalanceDest', 'newbalanceDest', 'balance_diff_orig', 
                'balance_diff_dest', 'transaction_type_code']
    
    # Keep only features that exist in the dataframe to avoid errors
    X = df[[col for col in features if col in df.columns]]
    y = df['isFraud']
    
    # --- 1. ISOLATION FOREST (Unsupervised Model) ---
    print("Running Isolation Forest...")
    # contamination=0.01 tells the model we estimate about 1% of the data to be fraudulent
    iso_forest = IsolationForest(contamination=0.01, random_state=42)
    
    # fit_predict returns -1 for anomalies and 1 for normal data
    iso_predictions = iso_forest.fit_predict(X)
    
    # Convert predictions: -1 becomes 1 (Fraud), 1 becomes 0 (Normal)
    df['iso_forest_flag'] = [1 if x == -1 else 0 for x in iso_predictions]
    
    
    # --- 2. RANDOM FOREST (Supervised Model) ---
    print("Running Random Forest...")
    # Split data so we can test the model on unseen data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the Random Forest. class_weight='balanced' helps with rare fraud cases.
    rf_model = RandomForestClassifier(class_weight='balanced', random_state=42, max_depth=5)
    rf_model.fit(X_train, y_train)
    
    # Make predictions on the entire dataset to show in the UI
    df['rf_flag'] = rf_model.predict(X)
    
    # Make predictions on just the test set to calculate fair accuracy metrics
    y_pred_test = rf_model.predict(X_test)
    
    # zero_division=0 prevents errors if our small test set has no fraud cases
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred_test),
        'precision': precision_score(y_test, y_pred_test, zero_division=0),
        'recall': recall_score(y_test, y_pred_test, zero_division=0),
        'f1_score': f1_score(y_test, y_pred_test, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred_test),
        'classification_report': classification_report(y_test, y_pred_test, zero_division=0)
    }
    
    # --- 3. COMBINE BOTH ---
    # We flag a transaction as ML-suspicious if EITHER model thinks it's fraud
    df['ml_flagged'] = ((df['iso_forest_flag'] == 1) | (df['rf_flag'] == 1)).astype(int)
    
    print("Models trained successfully!")
    return df, metrics, rf_model
