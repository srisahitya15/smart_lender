import os
import shutil
import pandas as pd
import numpy as np
import joblib
import config

class DataPreprocessor:
    def __init__(self):
        self.imputation_values = {}
        self.label_encoders = {}
        self.one_hot_encoder = None
        self.scaler = None
        self.feature_cols = []
        self.encoded_feature_names = []
        
    def fit(self, df):
        # 1. Store imputation values
        # Numerical cols
        for col in config.NUMERICAL_COLS:
            if col in df.columns:
                # Fill credit history with mode as it is binary 0/1, but mean works too. Let's use mode for credit history specifically, or mean. 
                # Let's check credit history: typically filled with mode (1.0).
                if col == 'Credit_History':
                    self.imputation_values[col] = df[col].mode()[0]
                else:
                    self.imputation_values[col] = df[col].mean()
        # Categorical cols
        for col in config.CATEGORICAL_COLS:
            if col in df.columns:
                self.imputation_values[col] = df[col].mode()[0]
                
    def transform(self, df, is_training=True):
        df_clean = df.copy()
        
        # Drop Loan_ID if present
        if 'Loan_ID' in df_clean.columns:
            df_clean = df_clean.drop(columns=['Loan_ID'])
            
        # Pre-clean Dependents
        if 'Dependents' in df_clean.columns:
            df_clean['Dependents'] = df_clean['Dependents'].astype(str).str.replace(r'3\+', '3', regex=True)
            df_clean['Dependents'] = df_clean['Dependents'].replace('nan', np.nan)
        
        # Impute missing values
        for col in config.NUMERICAL_COLS:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(self.imputation_values[col])
        for col in config.CATEGORICAL_COLS:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(self.imputation_values[col])
                
        # Target encoding (only in training)
        y = None
        if config.TARGET_COL in df_clean.columns:
            # Map Loan_Status to 0 and 1
            df_clean[config.TARGET_COL] = df_clean[config.TARGET_COL].map({'Y': 1, 'N': 0})
            if is_training:
                y = df_clean[config.TARGET_COL].values
                df_clean = df_clean.drop(columns=[config.TARGET_COL])
        
        # Encoding categorical
        from sklearn.preprocessing import LabelEncoder, OneHotEncoder
        
        binary_cols = ['Gender', 'Married', 'Education', 'Self_Employed']
        multi_cols = ['Dependents', 'Property_Area']
        
        # Label Encode binary cols
        for col in binary_cols:
            if col in df_clean.columns:
                if is_training:
                    le = LabelEncoder()
                    df_clean[col] = le.fit_transform(df_clean[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders[col]
                    # Handle unseen categories in inference
                    df_clean[col] = df_clean[col].astype(str).map(lambda s: s if s in le.classes_ else le.classes_[0])
                    df_clean[col] = le.transform(df_clean[col])
                    
        # OneHot Encode multi cols
        if is_training:
            self.one_hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            encoded_arr = self.one_hot_encoder.fit_transform(df_clean[multi_cols].astype(str))
            self.encoded_feature_names = self.one_hot_encoder.get_feature_names_out(multi_cols).tolist()
        else:
            encoded_arr = self.one_hot_encoder.transform(df_clean[multi_cols].astype(str))
            
        # Create DataFrame from encoded features
        df_encoded_multi = pd.DataFrame(encoded_arr, columns=self.encoded_feature_names, index=df_clean.index)
        
        # Drop original multi cols and concatenate encoded ones
        df_clean = df_clean.drop(columns=multi_cols)
        df_clean = pd.concat([df_clean, df_encoded_multi], axis=1)
        
        # Scale numerical features
        from sklearn.preprocessing import StandardScaler
        if is_training:
            self.scaler = StandardScaler()
            df_clean[config.NUMERICAL_COLS] = self.scaler.fit_transform(df_clean[config.NUMERICAL_COLS])
            self.feature_cols = df_clean.columns.tolist()
        else:
            # Reorder/align columns to match training
            for col in self.feature_cols:
                if col not in df_clean.columns:
                    df_clean[col] = 0.0
            df_clean = df_clean[self.feature_cols]
            df_clean[config.NUMERICAL_COLS] = self.scaler.transform(df_clean[config.NUMERICAL_COLS])
            
        if is_training:
            return df_clean, y
        return df_clean

def detect_and_copy_dataset():
    if os.path.exists(config.RAW_DATA_PATH):
        print(f"Dataset already exists at: {config.RAW_DATA_PATH}")
        return
    
    possible_sources = [
        r"C:\Users\harik\Downloads\loan_prediction.csv",
        r"C:\Users\harik\Downloads\loan_prediction (1).csv",
        r"..\loan_prediction.csv"
    ]
    for src in possible_sources:
        if os.path.exists(src):
            print(f"Found dataset at: {src}. Copying to {config.RAW_DATA_PATH}")
            shutil.copy(src, config.RAW_DATA_PATH)
            return
            
    raise FileNotFoundError("Could not locate the source dataset loan_prediction.csv.")

def load_data():
    detect_and_copy_dataset()
    df = pd.read_csv(config.RAW_DATA_PATH)
    print("\n--- DATASET INITIAL INFORMATION ---")
    print(f"Dataset Shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDatatype Summary:")
    print(df.dtypes)
    print("\nStatistical Summary:")
    print(df.describe(include='all'))
    return df

if __name__ == '__main__':
    # Test loading
    df = load_data()
    print("Done testing preprocessing script loading.")
