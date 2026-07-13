# SMART LENDER: Loan Eligibility Prediction System

Smart Lender is a production-ready, end-to-end Machine Learning web application designed to predict whether an applicant is eligible for a loan based on their demographic and financial profile. 

This system incorporates rigorous data cleaning, Exploratory Data Analysis (EDA) visualizations, hyperparameter tuning across 10 ML models, model serialization, a Flask backend server, and a premium glassmorphic dark-themed frontend dashboard.

---

## Key Features

- **Automated Data Cleaning**: Automatically handles missing entries via mean/mode imputations and cleans input constraints.
- **EDA Generation**: Automatically generates 11 distinct high-resolution analytics plots stored in `static/plots/`.
- **Multi-Model Training**: Fits and compares 10 classification algorithms:
  - Decision Tree, Random Forest, KNN, Logistic Regression, Naive Bayes, Support Vector Machine, Gradient Boosting, AdaBoost, Extra Trees, and XGBoost.
- **Auto-Selection & Grid Search**: Selects the best performing model based on testing accuracy (with preference for XGBoost if performance is comparable) and automatically tunes it using `GridSearchCV`.
- **Flask Web Server**: Integrates prediction forms, interactive visualization dashboards, custom financial suggestions, and support pages.
- **Premium Front-end**: Fully responsive dark mode styling utilizing Google Fonts (Outfit, Inter), Bootstrap 5, FontAwesome icons, glassmorphism card layouts, mouse-glow tracking cards, and dynamic submission load counters.
- **Automated Testing Suite**: Programmatic unit tests verifying data pipeline integrity, endpoints, and output schemas.

---

## Project Structure

```
Smart-Lender/
│
├── app.py                     # Flask application routes & Web backend
├── train_model.py             # ML model training and comparison script
├── preprocess.py              # Data cleaning and feature engineering
├── eda.py                     # Generates 11 EDA plots
├── predict.py                 # Loan prediction utility using serialized models
├── config.py                  # Shared configuration variables
├── test_all.py                # Integrated test suite for python scripts & Flask
├── requirements.txt           # Python dependency file
├── README.md                  # Project documentation
│
├── models/                    # Serialized model artifacts
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── encoder.pkl
│   └── feature_columns.pkl
│
├── templates/                 # Jinja2 HTML templates
│   ├── layout.html            # Base website skeleton with script imports
│   ├── home.html              # Dark glassmorphism landing page
│   ├── predict.html           # Prediction form page with validations
│   ├── result.html            # Dynamic result display card
│   ├── dashboard.html         # Interactive analytics plots and benchmarks
│   ├── about.html             # Parameter definitions and technology stack
│   └── contact.html           # Support request contact card
│
└── static/                    # Front-end static assets
    ├── css/
    │   └── style.css          # Glassmorphism, animations, and typography rules
    ├── js/
    │   └── main.js            # Hover animations, client validation, loaders
    └── plots/                 # 11 Generated high-res charts
```

---

## Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.8+** and **Git** installed on your system.

### 2. Environment Setup
Clone or navigate to the workspace directory and run:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Windows CMD:
.venv\Scripts\activate.bat
# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Workflow Execution

### Step 1: Preprocessing & EDA Plotting
To automatically scan for the dataset, copy it, and generate the 11 charts in the static folder, run:
```bash
python eda.py
```

### Step 2: Training and Hyperparameter Tuning
To train the 10 models, run comparison benchmarks, tune the best model with GridSearchCV, and serialize artifacts:
```bash
python train_model.py
```

### Step 3: Run Automated Test Suite
To verify the system components and web routes:
```bash
python test_all.py
```

### Step 4: Run Flask Web Server
To launch the interactive frontend:
```bash
python app.py
```
Open a browser and navigate to `http://127.0.0.1:5000/`.

---

## Machine Learning Details

### Features Utilized
1. **Gender**, **Married**, **Dependents**, **Education**, **Self_Employed**, **Property_Area** (Categorical inputs processed through Label Encoders / One-Hot Encoders).
2. **ApplicantIncome**, **CoapplicantIncome**, **LoanAmount**, **Loan_Amount_Term**, **Credit_History** (Numerical inputs scaled via StandardScaler).

### Model Tuning
During `train_model.py` execution, the ensemble classifiers are evaluated against cross-validated grids adjusting estimators, depths, and learning rates. The final selected model targets:
- **Training Accuracy**: ~94–96%
- **Testing Accuracy**: ~80–85% (avoiding overfitting)

---

## Future Improvements

- Add a database backend (e.g. SQLite/PostgreSQL) to store application history.
- Integrate real-time email notifications for support requests.
- Deploy via Docker containers to AWS / Heroku.

---

## License
This project is licensed under the MIT License - see the LICENSE file for details.
