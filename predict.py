import os
import pandas as pd
import numpy as np
import joblib
import config
from preprocess import DataPreprocessor

def predict_single(input_dict):
    """
    Runs prediction for a single loan application.
    input_dict must contain all feature keys:
      - Gender
      - Married
      - Dependents
      - Education
      - Self_Employed
      - ApplicantIncome
      - CoapplicantIncome
      - LoanAmount
      - Loan_Amount_Term
      - Credit_History
      - Property_Area
    """
    # Verify files
    if not os.path.exists(config.MODEL_PATH) or not os.path.exists(config.ENCODER_PATH):
        # Check backups as well
        if os.path.exists(config.MODEL_BACKUP_PATH) and os.path.exists(config.ENCODER_BACKUP_PATH):
            model = joblib.load(config.MODEL_BACKUP_PATH)
            preprocessor = joblib.load(config.ENCODER_BACKUP_PATH)
        else:
            raise FileNotFoundError("Serialized model files not found. Please train models first.")
    else:
        model = joblib.load(config.MODEL_PATH)
        preprocessor = joblib.load(config.ENCODER_PATH)
        
    # Standardize input keys to match DataFrame expectations
    # The columns expected in preprocess.py:
    # Categorical: Gender, Married, Dependents, Education, Self_Employed, Property_Area
    # Numerical: ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History
    
    # Map input schema
    data = {
        'Gender': str(input_dict.get('Gender', 'Male')),
        'Married': str(input_dict.get('Married', 'No')),
        'Dependents': str(input_dict.get('Dependents', '0')),
        'Education': str(input_dict.get('Education', 'Graduate')),
        'Self_Employed': str(input_dict.get('Self_Employed', 'No')),
        'ApplicantIncome': float(input_dict.get('ApplicantIncome', 0)),
        'CoapplicantIncome': float(input_dict.get('CoapplicantIncome', 0)),
        'LoanAmount': float(input_dict.get('LoanAmount', 0)),
        'Loan_Amount_Term': float(input_dict.get('Loan_Amount_Term', 360)),
        'Credit_History': float(input_dict.get('Credit_History', 1.0)),
        'Property_Area': str(input_dict.get('Property_Area', 'Urban'))
    }
    
    df_in = pd.DataFrame([data])
    
    # Transform
    df_trans = preprocessor.transform(df_in, is_training=False)
    
    # Predict
    pred = int(model.predict(df_trans)[0])
    
    # Get probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(df_trans)[0]
        prob_approved = float(probs[1])
        confidence = float(probs[pred])
    else:
        prob_approved = 1.0 if pred == 1 else 0.0
        confidence = 1.0
        
    status = 'Approved' if pred == 1 else 'Rejected'
    
    # Custom Recommendations
    recommendations = []
    if status == 'Rejected':
        if data['Credit_History'] == 0.0:
            recommendations.append("Improve your Credit Score: Pay off existing credit card debt, resolve defaults, and maintain zero late payments.")
        if data['ApplicantIncome'] + data['CoapplicantIncome'] < 3500:
            recommendations.append("Increase Total Family Income: Consider adding a co-applicant (e.g. spouse, parents) with active income streams to lower the Debt-to-Income ratio.")
        if data['LoanAmount'] > (data['ApplicantIncome'] + data['CoapplicantIncome']) * 0.4 * (data['Loan_Amount_Term'] / 12):
            recommendations.append("Reduce Loan Amount: The requested loan amount exceeds the threshold of your monthly income. Apply for a lower loan amount.")
        if data['Loan_Amount_Term'] < 180:
            recommendations.append("Extend Loan Term: A longer loan tenure reduces monthly EMI payments, increasing repayment feasibility.")
        if not recommendations:
            recommendations.append("Enhance overall profile by reducing existing personal debts and maintaining active bank transactions.")
    else:
        recommendations.append("Maintain Financial Discipline: Avoid taking new loans, closing credit card accounts, or incurring credit card debt before disbursement.")
        recommendations.append("Submit Verification Documents: Keep identity proofs, salary slips, and income tax statements ready to fast-track processing.")
        
    return {
        'status': status,
        'confidence': confidence,
        'probability_approved': prob_approved,
        'recommendations': recommendations
    }

if __name__ == '__main__':
    # Test predict
    test_record = {
        'Gender': 'Male',
        'Married': 'Yes',
        'Dependents': '2',
        'Education': 'Graduate',
        'Self_Employed': 'No',
        'ApplicantIncome': 5000,
        'CoapplicantIncome': 2000,
        'LoanAmount': 150,
        'Loan_Amount_Term': 360,
        'Credit_History': 1.0,
        'Property_Area': 'Semiurban'
    }
    try:
        res = predict_single(test_record)
        print("Prediction result test:", res)
    except Exception as e:
        print("Pre-training predict test failed (expected if not trained yet):", e)
