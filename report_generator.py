from fpdf import FPDF
import datetime

def generate_pdf_report(df, total_records, flagged_count):
    """
    Generates a PDF audit report using fpdf2.
    """
    print("Generating PDF Report...")
    
    # Create the PDF object
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    
    # --- HEADER ---
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(200, 10, txt="Financial Fraud & Audit Report", new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.ln(10) # Add a line break
    
    # --- SUMMARY SECTION ---
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(200, 10, txt="1. Summary", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("Helvetica", size=12)
    pdf.cell(200, 10, txt=f"Date of Report: {datetime.date.today()}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(200, 10, txt=f"Total Transactions Analyzed: {total_records}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(200, 10, txt=f"Total Suspicious Flags: {flagged_count}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    
    # --- DETAILS SECTION ---
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(200, 10, txt="2. Top 10 High-Risk Transactions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    
    # Get top 10 flagged transactions (sort by amount as a proxy for risk)
    # We use .copy() to avoid SettingWithCopyWarning
    flagged_df = df[df['is_suspicious'] == 1].sort_values(by='amount', ascending=False).head(10).copy()
    
    if len(flagged_df) == 0:
         pdf.cell(200, 10, txt="No suspicious transactions found.", new_x="LMARGIN", new_y="NEXT")
    else:
        # Create a simple table header
        pdf.set_font("Helvetica", style="B", size=9)
        pdf.cell(20, 10, "Step", border=1)
        pdf.cell(30, 10, "Type", border=1)
        pdf.cell(35, 10, "Amount", border=1)
        pdf.cell(100, 10, "Reasons", border=1, new_x="LMARGIN", new_y="NEXT")
        
        # Fill the table with rows
        pdf.set_font("Helvetica", size=8)
        for index, row in flagged_df.iterrows():
            pdf.cell(20, 10, str(row['step']), border=1)
            pdf.cell(30, 10, str(row['type']), border=1)
            pdf.cell(35, 10, f"${row['amount']:,.2f}", border=1)
            
            # Combine rules and ML flags into a single string
            reasons_lst = []
            if row.get('rule_flagged') == 1 and isinstance(row.get('audit_reasons'), str):
                 reasons_lst.append(row['audit_reasons'])
            if row.get('ml_flagged') == 1:
                 reasons_lst.append("Flagged by AI Models")
                 
            reasons = " | ".join(reasons_lst)
            
            # Truncate string if it's too long so it fits in the cell
            if len(reasons) > 60:
                reasons = reasons[:57] + "..."
            
            if reasons.strip() == "":
                 reasons = "Unknown"
                 
            pdf.cell(100, 10, reasons, border=1, new_x="LMARGIN", new_y="NEXT")

    # Save to file
    file_path = "audit_report.pdf"
    pdf.output(file_path)
    return file_path
