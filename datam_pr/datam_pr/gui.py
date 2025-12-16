import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib
matplotlib.use('TkAgg')

# Global variables
df = None
df_clean = None
current_canvas = None

# ---------------------------------------------------------
# Data Cleaning Function
# ---------------------------------------------------------
def clean_data(df):
    df = df.copy()

    # Fix column names
    df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

    # Clean Gender
    if "gender" in df.columns:
        df['gender'] = df['gender'].astype(str).str.lower().str.strip()
        df['gender'] = df['gender'].replace({
            'male': 'male',
            'female': 'female',
            'fmale': 'female',
            'femle': 'female',
            'f': 'female',
            'm': 'male'
        })

    # Fix negative income
    if "income" in df.columns:
        df['income'] = df['income'].apply(lambda x: np.nan if x < 0 else x)

    # Outlier Fixing with check for constant columns
    def fix_outliers(col):
        if col.nunique() <= 1:  # Skip if constant
            return col
        Q1 = col.quantile(0.25)
        Q3 = col.quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:  # Skip if IQR is zero
            return col
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return col.clip(lower, upper)

    for col in df.select_dtypes(include=np.number):
        df[col] = fix_outliers(df[col])

    # Convert "NULL" to NaN
    df = df.replace("NULL", np.nan)

    # Fix numeric columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='ignore')
            except:
                pass

    # Fill missing values - separate handling for numeric and categorical
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        elif df[col].dtype == 'object':
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")

    # Encoding only if needed for PCA
    for col in df.select_dtypes(include="object"):
        if df[col].nunique() < 50:  # Don't encode high-cardinality columns
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        else:
            df = df.drop(columns=[col])  # Drop high-cardinality columns for PCA

    return df

# ---------------------------------------------------------
# PCA Function
# ---------------------------------------------------------
def run_pca(df):
    # Ensure we only use numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for PCA")
    
    df_numeric = df[numeric_cols].dropna()
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_numeric)

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled_data)

    return pca, pca_data, df_numeric

# ---------------------------------------------------------
# GUI Functions
# ---------------------------------------------------------
def load_file():
    global df
    file_path = filedialog.askopenfilename(
        filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")]
    )

    if file_path:
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file_path)
            else:
                messagebox.showerror("Error", "Unsupported file format")
                return
                
            # Show dataset info
            info_text = f"Dataset loaded successfully!\n"
            info_text += f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n"
            info_text += f"Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}"
            messagebox.showinfo("Success", info_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file:\n{str(e)}")

def process_data():
    global df, df_clean, current_canvas
    
    if df is None:
        messagebox.showerror("Error", "Please load a dataset first.")
        return

    try:
        df_clean = clean_data(df)
        df_clean.to_csv("cleaned_data.csv", index=False)

        # Clear previous plot
        if current_canvas:
            current_canvas.get_tk_widget().pack_forget()
        
        # Show cleaning summary
        original_shape = df.shape
        cleaned_shape = df_clean.shape
        
        summary = f"Data cleaning completed!\n\n"
        summary += f"Original: {original_shape[0]} rows, {original_shape[1]} columns\n"
        summary += f"Cleaned: {cleaned_shape[0]} rows, {cleaned_shape[1]} columns\n"
        summary += f"Saved as: cleaned_data.csv"
        
        messagebox.showinfo("Done", summary)
        
    except Exception as e:
        messagebox.showerror("Error", f"Error during processing:\n{str(e)}")

def run_pca_and_plot():
    global df_clean, current_canvas
    
    if df_clean is None:
        messagebox.showerror("Error", "Please process the data first.")
        return

    try:
        pca, pca_data, df_numeric = run_pca(df_clean)
        
        # Clear previous plot if exists
        if current_canvas:
            current_canvas.get_tk_widget().pack_forget()
        
        # Create figure
        fig = plt.Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        
        # Create scatter plot
        scatter = ax.scatter(pca_data[:, 0], pca_data[:, 1], alpha=0.6, edgecolors='w', linewidth=0.5)
        ax.set_title("PCA Visualization", fontsize=14, fontweight='bold')
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)", fontsize=12)
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.2)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.2)
        
        # Add canvas to GUI
        canvas_frame = tk.Frame(window)
        canvas_frame.pack(pady=10)
        
        current_canvas = FigureCanvasTkAgg(fig, master=canvas_frame)
        current_canvas.draw()
        current_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Add save plot button
        def save_plot():
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
            )
            if file_path:
                fig.savefig(file_path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved to {file_path}")
        
        save_btn = tk.Button(canvas_frame, text="Save Plot", command=save_plot, width=15)
        save_btn.pack(pady=5)

        # Show PCA info
        evr = pca.explained_variance_ratio_
        total_variance = evr.sum()
        info_text = f"PCA Results:\n"
        info_text += f"PC1: {evr[0]:.3f} ({evr[0]:.1%})\n"
        info_text += f"PC2: {evr[1]:.3f} ({evr[1]:.1%})\n"
        info_text += f"Total Variance Explained: {total_variance:.1%}\n"
        info_text += f"Number of features used: {df_numeric.shape[1]}"
        
        messagebox.showinfo("PCA Info", info_text)
        
    except Exception as e:
        messagebox.showerror("Error", f"PCA failed:\n{str(e)}")

def show_data_info():
    global df, df_clean
    
    if df is None:
        messagebox.showerror("Error", "No data loaded")
        return
    
    info_window = tk.Toplevel(window)
    info_window.title("Dataset Information")
    info_window.geometry("600x400")
    
    text_widget = tk.Text(info_window, wrap=tk.WORD)
    text_widget.pack(expand=True, fill=tk.BOTH)
    
    info_text = "=== ORIGINAL DATASET ===\n"
    info_text += f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n\n"
    info_text += "Columns:\n"
    for col in df.columns:
        info_text += f"  - {col}: {df[col].dtype}\n"
    
    info_text += "\n=== CLEANED DATASET ===\n"
    if df_clean is not None:
        info_text += f"Shape: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns\n\n"
        info_text += "First 5 rows:\n"
        info_text += df_clean.head().to_string()
    else:
        info_text += "Not processed yet"
    
    text_widget.insert(1.0, info_text)
    text_widget.config(state=tk.DISABLED)

# ---------------------------------------------------------
# Create GUI Window
# ---------------------------------------------------------
window = tk.Tk()
window.title("Data Preprocessing + PCA Tool")
window.geometry("600x500")

# Title
title = tk.Label(window, text="Data Preprocessing + PCA GUI", font=("Arial", 16, "bold"))
title.pack(pady=15)

# Buttons Frame
button_frame = tk.Frame(window)
button_frame.pack(pady=10)

btn1 = tk.Button(button_frame, text="1. Load Dataset", command=load_file, width=20, height=2, bg="#e0e0e0")
btn1.grid(row=0, column=0, padx=5, pady=5)

btn2 = tk.Button(button_frame, text="2. Process & Clean Data", command=process_data, width=20, height=2, bg="#d4edda")
btn2.grid(row=0, column=1, padx=5, pady=5)

btn3 = tk.Button(button_frame, text="3. Run PCA & Plot", command=run_pca_and_plot, width=20, height=2, bg="#d1ecf1")
btn3.grid(row=0, column=2, padx=5, pady=5)

# Info button
info_btn = tk.Button(window, text="Show Dataset Info", command=show_data_info, width=20, height=1)
info_btn.pack(pady=10)

# Status bar
status_bar = tk.Label(window, text="Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
status_bar.pack(side=tk.BOTTOM, fill=tk.X)

# Instructions
instructions = tk.Label(window, 
    text="Instructions:\n1. Load dataset (CSV/Excel)\n2. Process & clean data\n3. Run PCA visualization",
    font=("Arial", 10), justify=tk.LEFT)
instructions.pack(pady=20)

window.mainloop()