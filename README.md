# PneumoScan — Flask App

Chest X-Ray Pneumonia Detection using ResNet-50 Transfer Learning.

## Project Structure

```
pneumonia-flask-app/
├── app.py                    ← Flask server
├── requirements.txt
├── pneumonia_resnet_model.keras  ← your trained model (place here)
├── class_indices.json            ← your class mapping (place here)
├── inference_config.json         ← threshold config (place here)
├── templates/
│   └── index.html
└── uploads/                  ← temp upload folder (auto-created)
```

## Setup

### 1. Place your model files
Copy these three files into the project root:
- `pneumonia_resnet_model.keras`
- `class_indices.json`
- `inference_config.json`

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```

Then open your browser at: **http://localhost:5000**

## How to use
1. Drag & drop a chest X-ray image (JPG/PNG) onto the upload zone
2. Click **Analyze X-Ray**
3. View the diagnostic report with probabilities and confidence

## Model Details
| Metric         | Value  |
|----------------|--------|
| Architecture   | ResNet-50 |
| Test Accuracy  | 92.93% |
| AUC Score      | 0.9663 |
| Sensitivity    | 97.18% |
| Specificity    | 81.62% |
| Threshold      | 0.25   |

## ⚠ Disclaimer
This tool is for **research and educational purposes only**.
It is not a substitute for professional medical diagnosis.
