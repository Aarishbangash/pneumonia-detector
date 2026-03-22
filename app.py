import os
import json
import numpy as np
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# ── Load model & config once at startup ──
print("Loading model...")
model = load_model("pneumonia_resnet_model.keras")
print("Model loaded.")

with open("inference_config.json") as f:
    THRESHOLD = json.load(f)["threshold"]

with open("class_indices.json") as f:
    class_indices = json.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_xray(img_path):
    img = image.load_img(img_path, target_size=(224, 224), color_mode='rgb')
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    prob = model.predict(img_array, verbose=0)[0][0]
    pred_class = 1 if prob > THRESHOLD else 0
    label = idx_to_class[pred_class]
    return label, float(prob)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload JPG or PNG.'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        label, prob = predict_xray(filepath)
        os.remove(filepath)  # clean up

        confidence = prob if label == 'PNEUMONIA' else 1 - prob
        normal_prob = 1 - prob

        return jsonify({
            'prediction': label,
            'pneumonia_probability': round(prob * 100, 2),
            'normal_probability':    round(normal_prob * 100, 2),
            'confidence':            round(confidence * 100, 2),
            'threshold':             THRESHOLD,
            'is_pneumonia':          label == 'PNEUMONIA'
        })

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
