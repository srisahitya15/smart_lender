import os

# Project Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
PLOTS_DIR = os.path.join(STATIC_DIR, 'plots')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

# Create directories if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

# Data Paths
RAW_DATA_PATH = os.path.join(BASE_DIR, 'loan_dataset.csv')

# Column definitions
CATEGORICAL_COLS = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
NUMERICAL_COLS = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
TARGET_COL = 'Loan_Status'

# Serialization paths
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'encoder.pkl')
FEATURE_COLS_PATH = os.path.join(BASE_DIR, 'feature_columns.pkl')

# Backup paths in models/ directory as well
MODEL_BACKUP_PATH = os.path.join(MODELS_DIR, 'model.pkl')
SCALER_BACKUP_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')
ENCODER_BACKUP_PATH = os.path.join(MODELS_DIR, 'encoder.pkl')
FEATURE_COLS_BACKUP_PATH = os.path.join(MODELS_DIR, 'feature_columns.pkl')
