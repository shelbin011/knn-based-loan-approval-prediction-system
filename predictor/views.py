import os
import pickle
from django.shortcuts import render
from django.conf import settings

# Helper function to load model
def preprocess_and_predict(features):
    try:
        model_path = os.path.join(settings.BASE_DIR, "loan_knn_model.pkl")
        scaler_path = os.path.join(settings.BASE_DIR, "scaler.pkl")
        
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
            
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)[0]
        return prediction, None
    except Exception as e:
        return None, str(e)


def index(request):
    if request.method == 'POST':
        try:
            # Extract features from form
            no_of_dependents = int(request.POST.get('no_of_dependents', 0))
            
            # Categories: Education (Graduate = 0, Not Graduate = 1)
            education = 0 if request.POST.get('education') == 'Graduate' else 1
            
            # Categories: Self Employed (No = 0, Yes = 1)
            self_employed = 1 if request.POST.get('self_employed') == 'Yes' else 0
            
            income_annum = float(request.POST.get('income_annum', 0))
            loan_amount = float(request.POST.get('loan_amount', 0))
            loan_term = float(request.POST.get('loan_term', 0))
            cibil_score = float(request.POST.get('cibil_score', 0))
            residential_assets = float(request.POST.get('residential_assets', 0))
            commercial_assets = float(request.POST.get('commercial_assets', 0))
            luxury_assets = float(request.POST.get('luxury_assets', 0))
            bank_assets = float(request.POST.get('bank_assets', 0))

            features = [
                no_of_dependents,
                education,
                self_employed,
                income_annum,
                loan_amount,
                loan_term,
                cibil_score,
                residential_assets,
                commercial_assets,
                luxury_assets,
                bank_assets
            ]

            prediction, error = preprocess_and_predict(features)
            
            context = {
                'prediction': prediction,
                'error': error,
            }
            return render(request, 'predictor/index.html', context)
        
        except ValueError as e:
            return render(request, 'predictor/index.html', {'error': 'Invalid input. Please enter numbers.'})
            
    # GET request
    return render(request, 'predictor/index.html')
