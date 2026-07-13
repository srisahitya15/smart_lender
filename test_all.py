import os
import unittest
import joblib
import pandas as pd
import numpy as np
import config
from app import app
import preprocess
import predict

class SmartLenderTestCase(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Set up a test record
        cls.test_record = {
            'Gender': 'Male',
            'Married': 'Yes',
            'Dependents': '1',
            'Education': 'Graduate',
            'Self_Employed': 'No',
            'ApplicantIncome': 6000.0,
            'CoapplicantIncome': 2000.0,
            'LoanAmount': 150.0,
            'Loan_Amount_Term': 360.0,
            'Credit_History': 1.0,
            'Property_Area': 'Semiurban'
        }
        cls.client = app.test_client()
        cls.client.testing = True

    def test_01_preprocessing_pipeline(self):
        """
        Verify preprocess.py can handle missing values and return structured data.
        """
        self.assertTrue(os.path.exists(config.RAW_DATA_PATH), "Dataset file not found.")
        df = pd.read_csv(config.RAW_DATA_PATH)
        
        preprocessor = preprocess.DataPreprocessor()
        preprocessor.fit(df)
        X, y = preprocessor.transform(df, is_training=True)
        
        self.assertEqual(len(X), len(df))
        self.assertEqual(len(y), len(df))
        self.assertTrue('Gender' in preprocessor.label_encoders)
        self.assertTrue(len(preprocessor.feature_cols) > 0)
        
    def test_02_serialized_files_exist(self):
        """
        Check that all serialized pickles are generated and exist.
        """
        # Note: If tests run before training, these might fail, so we check existence assuming training has run.
        # We will train the model in the test suite setup if not present.
        if not os.path.exists(config.MODEL_PATH):
            print("Model files not found at root, triggering train_model.py...")
            import train_model
            train_model.train_and_evaluate()
            
        self.assertTrue(os.path.exists(config.MODEL_PATH))
        self.assertTrue(os.path.exists(config.ENCODER_PATH))
        self.assertTrue(os.path.exists(config.SCALER_PATH))
        self.assertTrue(os.path.exists(config.FEATURE_COLS_PATH))
        
    def test_03_prediction_logic(self):
        """
        Test predict_single outputs structure.
        """
        res = predict.predict_single(self.test_record)
        self.assertIn('status', res)
        self.assertIn('confidence', res)
        self.assertIn('probability_approved', res)
        self.assertIn('recommendations', res)
        self.assertIn(res['status'], ['Approved', 'Rejected'])
        self.assertTrue(0.0 <= res['confidence'] <= 1.0)
        self.assertTrue(0.0 <= res['probability_approved'] <= 1.0)
        self.assertTrue(len(res['recommendations']) > 0)

    def test_04_flask_routes_get(self):
        """
        Test GET routes return HTTP 200.
        """
        routes = ['/', '/predict', '/dashboard', '/about', '/contact']
        for r in routes:
            response = self.client.get(r)
            self.assertEqual(response.status_code, 200, f"Route {r} failed with status {response.status_code}")

    def test_05_flask_prediction_post(self):
        """
        Test POST /predict route submits and returns result.
        """
        response = self.client.post('/predict', data=self.test_record, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'LOAN ELIGIBILITY', response.data)
        self.assertIn(b'Confidence', response.data)

    def test_06_flask_error_handler(self):
        """
        Verify that 404 errors render the standard custom layout page.
        """
        response = self.client.get('/invalid-page-path-123')
        self.assertEqual(response.status_code, 404)
        self.assertIn(b'404 Not Found', response.data)

    def test_07_eda_plots_exist(self):
        """
        Assert that all 11 plots are properly generated and saved in static/plots.
        """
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
        for plot in plot_names:
            plot_path = os.path.exists(os.path.join(config.PLOTS_DIR, plot))
            self.assertTrue(plot_path, f"Plot {plot} was not found in static/plots/")

if __name__ == '__main__':
    unittest.main()
