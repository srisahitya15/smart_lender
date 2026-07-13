import os
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, redirect, url_for, jsonify
import config
import predict

app = Flask(__name__)

# Ensure directories exist
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)

def get_dataset_stats():
    """
    Computes statistics from the raw loan dataset for the dashboard.
    """
    if not os.path.exists(config.RAW_DATA_PATH):
        return None
        
    try:
        df = pd.read_csv(config.RAW_DATA_PATH)
        total_records = len(df)
        approved = df[df['Loan_Status'] == 'Y']
        rejected = df[df['Loan_Status'] == 'N']
        
        stats = {
            'total': total_records,
            'approved_count': len(approved),
            'approved_pct': round((len(approved) / total_records) * 100, 2) if total_records > 0 else 0,
            'rejected_count': len(rejected),
            'rejected_pct': round((len(rejected) / total_records) * 100, 2) if total_records > 0 else 0,
            'avg_income': round(df['ApplicantIncome'].mean(), 2) if 'ApplicantIncome' in df.columns else 0,
            'avg_loan': round(df['LoanAmount'].mean(), 2) if 'LoanAmount' in df.columns else 0,
            'credit_history_pct': round(df['Credit_History'].mean() * 100, 2) if 'Credit_History' in df.columns else 0
        }
        return stats
    except Exception as e:
        print(f"Error computing dataset stats: {e}")
        return None

def get_model_comparison():
    """
    Loads model evaluation and comparison data for the dashboard.
    """
    comparison_path = os.path.join(config.MODELS_DIR, 'model_comparison.pkl')
    if not os.path.exists(comparison_path):
        return []
    try:
        df_results = pd.read_pickle(comparison_path)
        # Format decimal values to nice percentages/floats
        for col in ['Train Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']:
            if col in df_results.columns:
                df_results[col] = df_results[col].apply(lambda x: round(x * 100, 2))
        return df_results.to_dict(orient='records')
    except Exception as e:
        print(f"Error reading model comparison results: {e}")
        return []

def get_best_model_details():
    """
    Loads final chosen model performance metadata.
    """
    metrics_path = os.path.join(config.MODELS_DIR, 'metrics_summary.pkl')
    if not os.path.exists(metrics_path):
        return {
            'best_model_name': 'Not Trained Yet',
            'train_accuracy': 0.0,
            'test_accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }
    try:
        metrics = joblib.load(metrics_path)
        return {
            'best_model_name': metrics.get('best_model_name', 'Unknown'),
            'train_accuracy': round(metrics.get('train_accuracy', 0.0) * 100, 2),
            'test_accuracy': round(metrics.get('test_accuracy', 0.0) * 100, 2),
            'precision': round(metrics.get('precision', 0.0) * 100, 2),
            'recall': round(metrics.get('recall', 0.0) * 100, 2),
            'f1_score': round(metrics.get('f1_score', 0.0) * 100, 2)
        }
    except Exception as e:
        print(f"Error reading metrics summary: {e}")
        return {}

@app.route('/')
def home():
    stats = get_dataset_stats() or {}
    model_details = get_best_model_details()
    return render_template('home.html', stats=stats, model_details=model_details)

@app.route('/predict', methods=['GET', 'POST'])
def predict_route():
    if request.method == 'POST':
        try:
            # Parse features
            form_data = {
                'Gender': request.form.get('Gender', 'Male'),
                'Married': request.form.get('Married', 'No'),
                'Dependents': request.form.get('Dependents', '0'),
                'Education': request.form.get('Education', 'Graduate'),
                'Self_Employed': request.form.get('Self_Employed', 'No'),
                'ApplicantIncome': float(request.form.get('ApplicantIncome', 0)),
                'CoapplicantIncome': float(request.form.get('CoapplicantIncome', 0)),
                'LoanAmount': float(request.form.get('LoanAmount', 0)),
                'Loan_Amount_Term': float(request.form.get('Loan_Amount_Term', 360)),
                'Credit_History': float(request.form.get('Credit_History', 1.0)),
                'Property_Area': request.form.get('Property_Area', 'Urban')
            }
            
            # Predict
            res = predict.predict_single(form_data)
            
            # Render result
            return render_template(
                'result.html',
                status=res['status'],
                confidence=round(res['confidence'] * 100, 2),
                probability_approved=round(res['probability_approved'] * 100, 2),
                recommendations=res['recommendations'],
                input_data=form_data
            )
            
        except Exception as e:
            # Render error on the result page or back on form
            return render_template(
                'predict.html',
                error=f"Prediction failed: {str(e)}",
                form_data=request.form
            )
            
    return render_template('predict.html', form_data={})

@app.route('/dashboard')
def dashboard():
    stats = get_dataset_stats() or {}
    model_comparison = get_model_comparison()
    best_model = get_best_model_details()
    
    # Verify if plots exist
    plot_names = [
        'loan_status_count.png',
        'gender_vs_loan_status.png',
        'education_vs_loan_status.png',
        'property_area_vs_loan_status.png',
        'income_distribution.png',
        'loan_amount_distribution.png',
        'applicant_income_histogram.png',
        'correlation_heatmap.png',
        'boxplots.png',
        'pairplot.png',
        'credit_history_analysis.png'
    ]
    plots = {}
    for plot_name in plot_names:
        plots[plot_name] = os.path.exists(os.path.join(config.PLOTS_DIR, plot_name))
        
    return render_template(
        'dashboard.html',
        stats=stats,
        model_comparison=model_comparison,
        best_model=best_model,
        plots=plots
    )

@app.route('/about')
def about():
    model_details = get_best_model_details()
    return render_template('about.html', model_details=model_details)

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    success_message = None
    if request.method == 'POST':
        success_message = "Thank you for reaching out! Our underwriting support team will contact you shortly."
    return render_template('contact.html', success_message=success_message)

@app.errorhandler(404)
def page_not_found(e):
    return render_template('layout.html', error_title="404 Not Found", error_message="The requested page could not be located."), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('layout.html', error_title="500 Internal Server Error", error_message="Something went wrong on the server. Please verify if the models have been trained."), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
