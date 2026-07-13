import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
import config
import preprocess

def clean_data_for_eda(df):
    """
    Cleans data for EDA plots without scaling so labels make intuitive sense.
    """
    df_clean = df.copy()
    
    # Clean Dependents
    if 'Dependents' in df_clean.columns:
        df_clean['Dependents'] = df_clean['Dependents'].astype(str).str.replace(r'3\+', '3', regex=True)
        df_clean['Dependents'] = df_clean['Dependents'].replace('nan', np.nan)
        
    # Impute missing values with Mode/Mean
    for col in config.NUMERICAL_COLS:
        if col in df_clean.columns:
            if col == 'Credit_History':
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
                
    for col in config.CATEGORICAL_COLS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
            
    return df_clean

def generate_eda_plots():
    print("Generating EDA plots...")
    df_raw = preprocess.load_data()
    df = clean_data_for_eda(df_raw)
    
    # Use a clean modern dark/light styling theme for plots
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    
    # 1. Loan Status Count Plot
    plt.figure()
    sns.countplot(x='Loan_Status', data=df, palette='viridis')
    plt.title('Loan Approval Status Count')
    plt.xlabel('Loan Approved (Y/N)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'loan_status_count.png'), dpi=300)
    plt.close()
    
    # 2. Gender vs Loan Status
    plt.figure()
    sns.countplot(x='Gender', hue='Loan_Status', data=df, palette='coolwarm')
    plt.title('Loan Status by Gender')
    plt.xlabel('Gender')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'gender_vs_loan_status.png'), dpi=300)
    plt.close()
    
    # 3. Education vs Loan Status
    plt.figure()
    sns.countplot(x='Education', hue='Loan_Status', data=df, palette='mako')
    plt.title('Loan Status by Education')
    plt.xlabel('Education Level')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'education_vs_loan_status.png'), dpi=300)
    plt.close()
    
    # 4. Property Area vs Loan Status
    plt.figure()
    sns.countplot(x='Property_Area', hue='Loan_Status', data=df, palette='cubehelix')
    plt.title('Loan Status by Property Area')
    plt.xlabel('Property Area Type')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'property_area_vs_loan_status.png'), dpi=300)
    plt.close()
    
    # 5. Income Distribution
    plt.figure()
    sns.kdeplot(df['ApplicantIncome'], label='Applicant Income', fill=True, color='blue', alpha=0.5)
    sns.kdeplot(df['CoapplicantIncome'], label='Coapplicant Income', fill=True, color='orange', alpha=0.5)
    plt.title('Income Distribution Comparison')
    plt.xlabel('Income Amount')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'income_distribution.png'), dpi=300)
    plt.close()
    
    # 6. Loan Amount Distribution
    plt.figure()
    sns.histplot(df['LoanAmount'], kde=True, color='green', bins=30)
    plt.title('Loan Amount Distribution')
    plt.xlabel('Loan Amount (in Thousands)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'loan_amount_distribution.png'), dpi=300)
    plt.close()
    
    # 7. Applicant Income Histogram
    plt.figure()
    sns.histplot(df['ApplicantIncome'], kde=True, color='purple', bins=30)
    plt.title('Applicant Income Distribution')
    plt.xlabel('Applicant Income')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'applicant_income_histogram.png'), dpi=300)
    plt.close()
    
    # 8. Correlation Heatmap (only numeric columns)
    plt.figure(figsize=(8, 6))
    numeric_df = df[config.NUMERICAL_COLS].copy()
    # Map target col for correlation as well
    numeric_df['Loan_Status_Numeric'] = df['Loan_Status'].map({'Y': 1, 'N': 0})
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Numerical Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'correlation_heatmap.png'), dpi=300)
    plt.close()
    
    # 9. Boxplots of Income and Loan Amount by Status
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.boxplot(ax=axes[0], x='Loan_Status', y='ApplicantIncome', data=df, palette='Set2')
    axes[0].set_title('Applicant Income by Loan Status')
    axes[0].set_yscale('log') # using log scale to handle outliers gracefully
    axes[0].set_ylabel('Applicant Income (Log Scale)')
    
    sns.boxplot(ax=axes[1], x='Loan_Status', y='LoanAmount', data=df, palette='Set2')
    axes[1].set_title('Loan Amount by Loan Status')
    axes[1].set_ylabel('Loan Amount (in Thousands)')
    plt.suptitle('Outlier & Distribution Analysis by Loan Status')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'boxplots.png'), dpi=300)
    plt.close()
    
    # 10. Pairplot
    # We select key numeric metrics and clean them for the pairplot
    pairplot_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Status']
    try:
        g = sns.pairplot(df[pairplot_cols], hue='Loan_Status', palette='husl', corner=True)
        g.fig.suptitle('Pairplot of Numerical Features', y=1.02)
        g.savefig(os.path.join(config.PLOTS_DIR, 'pairplot.png'), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error generating pairplot: {e}. Generating simplified pairplot.")
        plt.figure()
        sns.scatterplot(x='ApplicantIncome', y='LoanAmount', hue='Loan_Status', data=df)
        plt.title('Applicant Income vs Loan Amount')
        plt.tight_layout()
        plt.savefig(os.path.join(config.PLOTS_DIR, 'pairplot.png'), dpi=300)
        plt.close()
    
    # 11. Credit History Analysis
    plt.figure()
    # Credit History is 0.0 or 1.0. Let's make it look nicer for display.
    credit_df = df.copy()
    credit_df['Credit_History'] = credit_df['Credit_History'].map({1.0: 'Yes (1.0)', 0.0: 'No (0.0)'})
    sns.countplot(x='Credit_History', hue='Loan_Status', data=credit_df, palette='Set1')
    plt.title('Loan Approval by Credit History')
    plt.xlabel('Has Credit History')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'credit_history_analysis.png'), dpi=300)
    plt.close()
    
    print("EDA plots successfully generated and saved to static/plots/")

if __name__ == '__main__':
    generate_eda_plots()
