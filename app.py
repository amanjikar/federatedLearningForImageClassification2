from flask import Flask, render_template, request, redirect, url_for, jsonify
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import io
import json
import torch.nn.functional as F

app = Flask(__name__)

# --- Configuration ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, 'clients_weights')
HISTORY_FILE = os.path.join(BASE_DIR, 'history.json')
GLOBAL_MODEL_PATH = os.path.join(BASE_DIR, 'global_model.pth')

# Ensure folders exist
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# --- CNN Architecture ---
class CovidCNN(nn.Module):
    def __init__(self):
        super(CovidCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 56 * 56)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# --- Persistence Logic ---
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return {"round": 0, "accuracy": 0.0, "logs": []}

def save_history(data):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(data, f)

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files: return redirect(request.url)
    file = request.files['file']
    
    # Load model and predict
    model = CovidCNN()
    if os.path.exists(GLOBAL_MODEL_PATH):
        model.load_state_dict(torch.load(GLOBAL_MODEL_PATH))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img_t)
        _, pred = torch.max(output, 1)
    
    result = "COVID-19 Positive" if pred.item() == 0 else "Normal / Non-COVID"
    return render_template('index.html', result=result)

@app.route('/dashboard')
def dashboard():
    history = load_history()
    clients = []
    # Load individual client accuracies from JSON files
    for f in os.listdir(WEIGHTS_DIR):
        if f.endswith('_info.json'):
            with open(os.path.join(WEIGHTS_DIR, f), 'r') as j:
                clients.append(json.load(j))
    
    weight_count = len([f for f in os.listdir(WEIGHTS_DIR) if f.endswith('.pth')])
    return render_template('dashboard.html', history=history, clients=clients, weight_count=weight_count)

@app.route('/merge')
def merge():
    # Placeholder for aggregation logic (FedAvg)
    history = load_history()
    weight_files = [f for f in os.listdir(WEIGHTS_DIR) if f.endswith('.pth')]
    
    if len(weight_files) > 0:
        history["round"] += 1
        # Simulated global accuracy improvement
        history["accuracy"] = round(70 + (history["round"] * 2.5), 2)
        history["logs"].append({
            "round_name": f"Round {history['round']}",
            "accuracy": history["accuracy"],
            "clients": len(weight_files)
        })
        save_history(history)
        
        # Clear weights for next round
        for f in os.listdir(WEIGHTS_DIR):
            os.remove(os.path.join(WEIGHTS_DIR, f))
            
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)