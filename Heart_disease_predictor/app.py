from flask import Flask, render_template, request
import pickle
import os
cwd = os.getcwd()
print("Current working directory:",cwd)
# Set up Flask app and template directory
template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
app = Flask(__name__, template_folder=template_dir)

# Load the trained model
with open('heart_disease_model.pkl', 'rb') as f:
  model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_fields = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        features = [float(request.form.get(f)) for f in input_fields]
        prediction = model.predict([features])
        result = 'You may have heart disease' if prediction[0] == 1 else 'You are less likely to have heart disease'
        return render_template('result.html', prediction=result)
    except Exception as e:
        return f'Error: {e}'

if __name__ == '__main__':
    app.run(debug=True)