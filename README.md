# SMART LENDER: Loan Eligibility Prediction System

## Repository Structure

Following the AI/ML academic template guidelines, this repository is organized into distinct project lifecycle phases:

```
Smart-Lender/
│
├── 1. Brainstorming & Ideation/   # Project conceptualization records
├── 2. Requirement Analysis/       # Functional and non-functional specifications
├── 3. Project Design Phase/       # System architecture and data flow design
├── 4. Project Planning Phase/      # Development timeline and Gantt charts
├── 5. Project Development Phase/   # Working codebase, model code, and server routes
├── 6.Project Testing/             # Unit tests and validation logs
├── 7.Project Documentation/       # Technical reports, abstract, and design sheets
└── 8.Project Demonstration/       # Live demo instructions and video links
```

---

## 1. Project Title
**SMART LENDER: Loan Eligibility Prediction System**

---

## 2. Abstract
In modern retail banking, loan approval processes are often bottlenecked by manual underwriting, leading to high processing times and operational inefficiencies. *Smart Lender* is an automated end-to-end Machine Learning classification system designed to instantly predict loan eligibility based on applicant profiles. By assessing key demographic factors (Gender, Marital Status, Dependents, Education) and financial indicators (Applicant Income, Co-applicant Income, Loan Amount, Loan Term, and Credit History), the system evaluates applicant risk. 

Ten distinct classifier algorithms were trained, benchmarked, and hyperparameter-tuned. A regularized Random Forest Ensemble was chosen as the production estimator, yielding a **94.91% Training Accuracy** and **83.74% Testing Accuracy**. The backend is powered by a Flask server, exposing prediction endpoints and a premium visual analytics dashboard built with a dark glassmorphic design system.

---

## 3. Problem Statement
Manual loan evaluation is slow, subjective, and prone to human error. Loan officers must parse voluminous financial records to determine creditworthiness. Delaying decisions harms customer experience, while incorrect approvals lead to increased Non-Performing Assets (NPAs) for banking institutions. 

**Smart Lender** addresses this challenge by building a fast, objective, data-driven binary classifier. It predicts whether a loan should be approved (`Y`) or rejected (`N`) based on historical credit trends, minimizing underwriting latency to less than one second while keeping classification errors low.

---

## 4. Features
- **Exploratory Data Analysis (EDA)**: Automatic generation of 11 distinct high-resolution plots mapping correlation metrics, distribution profiles, and demographic relationships.
- **Ensemble Classifier Benchmarking**: Evaluates 10 machine learning models (Decision Tree, Random Forest, KNN, Logistic Regression, Naive Bayes, SVM, Gradient Boosting, AdaBoost, Extra Trees, and XGBoost).
- **Hyperparameter Grid Search**: Employs cross-validation splits to optimize Random Forest parameters and control overfitting.
- **Interactive Underwriting Dashboard**: High-fidelity dark mode analytics interface presenting model benchmarks and feature distributions.
- **Intelligent Underwriting Engine**: Provides instant eligibility recommendations, confidence percentages, and action items to improve candidate profiles.
- **Support Panel**: Direct contact pathway for underwriting support.

---

## 5. Tech Stack
- **Languages**: Python 3.8+, HTML5, CSS3, JavaScript (ES6)
- **Machine Learning**: Scikit-Learn, XGBoost, Joblib, NumPy, Pandas
- **Data Visualization**: Matplotlib, Seaborn
- **Backend Web Server**: Flask, Gunicorn
- **Frontend CSS Framework**: Bootstrap 5, FontAwesome Icons, Google Fonts (Outfit, Inter)

---

## 6. Installation Steps

### Clone & Initialize Environment
```bash
# Clone the repository
git clone https://github.com/srisahitya15/Smart-Lender.git
cd Smart-Lender

# Create a virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

### Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 7. Usage Instructions

### Running Preprocessing and EDA
To process raw data and generate the 11 analytics charts:
```bash
python eda.py
```

### Running Model Training
To train the 10 models, benchmark metrics, and save serialized classifiers:
```bash
python train_model.py
```

### Running Automated Test Suite
To run code integrity checks:
```bash
python test_all.py
```

### Running Web Application
To launch the Flask localhost server:
```bash
python app.py
```
Open https://smart-lender-2-yppu.onrender.com in your browser.

---

## 8. Screenshots
*(Visualizations are saved directly inside `static/plots/`)*
- **Demographics Plot**: `<img width="1920" height="1080" alt="Screenshot (11)" src="https://github.com/user-attachments/assets/6e84ac62-8dc4-49f6-91a9-eef0cf1af913" />
`
- **Correlation Heatmap**: `<img width="1920" height="1080" alt="Screenshot (12)" src="https://github.com/user-attachments/assets/5643d6c5-bc09-491c-b99d-f5410c252c65" />
`
- **Income Distributions**: `<img width="1920" height="1080" alt="Screenshot (10)" src="https://github.com/user-attachments/assets/8a2050a2-c35d-4e2a-89e7-9833e40adb47" />
`

---

## 9. Future Scope
- **Alternative Data Integration**: Incorporate social media, utility bills, and transaction histories to score unbanked applicants.
- **Explainable AI (XAI)**: Implement SHAP or LIME to provide clear explanations of model decisions to credit officers.
- **Database Persistence**: Add SQLite or PostgreSQL integration to track loan history.
- **CI/CD Deployment**: Deploy using Docker on AWS ECS or Heroku containers.

---

## 10. Team Member Details
- **Sri Sahitya** ([@srisahitya15](https://github.com/srisahitya15)) 
- **Sri Laxmi Sahitya** Gundapuneedi ([sahityachowdary15@gmail.com]) - Team lead
- **Baby Kamana** ([babykamana092@gmail.com)) - Team Member
- **Ippili Vamsi** ([ippilik87@gmail.com))  - Team Member




