import streamlit as st
import pandas as pd
import plotly.express as px

# Import our custom modules
from utils import load_data, preprocess_data
from audit_rules import apply_audit_rules, check_benfords_law
from fraud_model import train_and_evaluate_models
from report_generator import generate_pdf_report

# Setup the page 
st.set_page_config(page_title="Fraud & Audit Hub", layout="wide")

st.title("🛡️ AI Financial Fraud Detection & Audit System")
st.markdown("Upload a CSV file of transactions to run machine learning and rule-based audit checks.")

# Sidebar - File Upload
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    st.sidebar.success("File uploaded successfully!")
    
    if st.sidebar.button("Run Audit & ML Analysis"):
        with st.spinner("Analyzing data... (This might take a moment)"):
            
            # 1. Load and process data
            df = load_data(uploaded_file)
            df = preprocess_data(df)
            
            # 2. Run Rule-Based Audits
            df = apply_audit_rules(df)
            benford_df = check_benfords_law(df)
            
            # 3. Run Machine Learning Models
            df, metrics, rf_model = train_and_evaluate_models(df)
            
            # 4. Final Combination
            # Flag a transaction if EITHER the Audit Rules OR the ML found it suspicious
            df['is_suspicious'] = ((df['rule_flagged'] == 1) | (df['ml_flagged'] == 1)).astype(int)
            
            # Calculate high level statistics
            total_records = len(df)
            flagged_count = df['is_suspicious'].sum()
            fraud_percent = (flagged_count / total_records) * 100 if total_records > 0 else 0
            
            # Store everything in session state so it doesn't disappear when changing tabs
            st.session_state['df'] = df
            st.session_state['metrics'] = metrics
            st.session_state['benford_df'] = benford_df
            st.session_state['total_records'] = total_records
            st.session_state['flagged_count'] = flagged_count
            st.session_state['fraud_percent'] = fraud_percent

# If data has been analyzed, display the UI tabs
if 'df' in st.session_state:
    df = st.session_state['df']
    
    # Create 4 tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "⚠️ Flagged Transactions", "📈 Visualizations", "🤖 Model Performance"])
    
    with tab1:
        st.subheader("High-Level Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Transactions", f"{st.session_state['total_records']:,}")
        col2.metric("Flagged as Suspicious", f"{st.session_state['flagged_count']:,}")
        col3.metric("Suspicious %", f"{st.session_state['fraud_percent']:.2f}%")
        
        st.write("---")
        st.subheader("Data Preview (First 5 Rows)")
        st.dataframe(df.head())
        
        # PDF Generation Button
        st.write("---")
        st.subheader("Download Full Report")
        if st.button("Generate PDF Report"):
            pdf_path = generate_pdf_report(df, st.session_state['total_records'], st.session_state['flagged_count'])
            
            # Render a download button
            with open(pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_file,
                    file_name="audit_report.pdf",
                    mime="application/pdf"
                )

    with tab2:
        st.subheader("Transactions Requiring Review")
        # Filter for only suspicious rows
        suspicious_df = df[df['is_suspicious'] == 1].copy()
        
        # Select important columns to show (fallback if missing)
        cols_to_show = ['step', 'type', 'amount', 'nameOrig', 'nameDest', 'audit_reasons', 'ml_flagged', 'rule_flagged']
        cols_to_show = [c for c in cols_to_show if c in suspicious_df.columns]
        
        st.dataframe(suspicious_df[cols_to_show])

    with tab3:
        st.subheader("Visual Analysis")
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.write("**Fraud by Transaction Type**")
            # Group by 'type' to see where fraud is happening most
            fraud_by_type = df[df['is_suspicious'] == 1].groupby('type').size().reset_index(name='count')
            if not fraud_by_type.empty:
                fig1 = px.bar(fraud_by_type, x='type', y='count', color='type')
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.write("No suspicious transactions to plot.")
                
        with col_chart2:
            st.write("**Transaction Amount Distribution**")
            # Limit to amounts < 1M for better visibility (filters outliers in chart)
            filtered_df = df[df['amount'] < 1000000]
            if not filtered_df.empty:
                fig2 = px.histogram(filtered_df, x="amount", nbins=40, color="is_suspicious", barmode="overlay")
                st.plotly_chart(fig2, use_container_width=True)

        st.write("---")
        st.write("**Benford's Law Check (First Digits)**")
        
        benford_df = st.session_state['benford_df']
        # 'Melt' the dataframe so Plotly can easily plot actual vs expected side by side
        benford_melted = benford_df.melt(id_vars='Digit', var_name='Type', value_name='Percentage')
        fig3 = px.bar(benford_melted, x='Digit', y='Percentage', color='Type', barmode='group')
        st.plotly_chart(fig3, use_container_width=True)


    with tab4:
        st.subheader("Supervised ML Performance (Random Forest)")
        st.write("How well did our historical data model perform on a test split?")
        
        metrics = st.session_state['metrics']
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        col_m2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
        col_m3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
        col_m4.metric("F1 Score", f"{metrics['f1_score'] * 100:.2f}%")
        
        st.write("---")
        st.text("Detailed Classification Report:")
        st.text(metrics['classification_report'])
        
        # Provide beginner-friendly explanation
        st.info('''
        **Beginner's Guide to Metrics:**
        - **Accuracy**: Overall, how often is the model completely right?
        - **Precision**: When the model yells "FRAUD!", how often is it actually fraud? (Low precision = many false alarms).
        - **Recall**: Out of all the real fraud, how much did the model find? (Low recall = missing a lot of fraud).
        - **F1 Score**: A combined score that balances Precision and Recall.
        ''')
