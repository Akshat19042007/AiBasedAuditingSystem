# 🛡️ AI Financial Fraud Detection & Audit System

A beginner-friendly data science project that combines rule-based heuristic auditing with Machine Learning (Isolation Forest & Random Forest) to evaluate financial transactions for fraud.

## 🚀 How to Run

1. **Install Dependencies**
   Open your terminal and run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Dashboard**
   Run the following command in the same folder where the scripts are saved:
   ```bash
   streamlit run app.py
   ```

3. **Upload Data**
   - When the web browser opens, upload the `sample_data.csv` provided.
   - Click **Run Audit & ML Analysis** in the sidebar.

## 🗂️ Project Structure

- `app.py`: The main Streamlit dashboard UI.
- `utils.py`: Data loading and basic cleaning.
- `audit_rules.py`: Hardcoded rules (like high amounts, duplicates, and Benford's Law).
- `fraud_model.py`: The Machine Learning models (Unsupervised & Supervised).
- `report_generator.py`: Converts results into a downloadable PDF report.

## 🧠 Approach

1. **Rule-Based Audits**: Fast and highly interpretable checks based on strict logic.
2. **Machine Learning Models**:
   - *Isolation Forest*: Looks for outliers (does not need labels).
   - *Random Forest*: Learns from past patterns based on the `isFraud` column.
