from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import base64, io, json, os
from datetime import datetime

app = FastAPI()

# ── Load Model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = models.mobilenet_v2(pretrained=False)
for param in model.features.parameters():
    param.requires_grad = False
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, 2)
model.load_state_dict(torch.load(
    'mobilenet_waste_classifier.pth',
    map_location=torch.device('cpu')
))
model.eval()
print("Model loaded!")

CLASS_NAMES = ['Organic', 'Recyclable']

inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ── Analytics Storage ─────────────────────────────────────────────────────────
DATA_FILE = "inferences.json"

def load_data():
    if not os.path.exists(DATA_FILE):
        return []
    with open(DATA_FILE, "r") as f:
        return json.load(f)

def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)

def log_inference(label, confidence):
    data = load_data()
    data.append({
        "label":      label,
        "confidence": round(confidence, 3),
        "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    save_data(data)

# ── API Endpoints ─────────────────────────────────────────────────────────────
class ImageRequest(BaseModel):
    image: str   # base64 encoded

@app.get("/health")
def health():
    return {"status": "running", "model": "MobileNetV2"}

@app.post("/classify")
def classify(req: ImageRequest):
    try:
        # Decode image
        img_bytes = base64.b64decode(req.image)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Preprocess
        input_tensor = inference_transform(image).unsqueeze(0)

        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)
            label = CLASS_NAMES[predicted.item()]
            conf_value = confidence.item()

        # Map to organic/inorganic
        final_label = "organic" if label == "Organic" else "inorganic"

        # Log it
        log_inference(final_label, conf_value)

        return {
            "label":      final_label,
            "raw_label":  label,
            "confidence": round(conf_value, 3)
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/analytics")
def analytics():
    data = load_data()
    total = len(data)
    if total == 0:
        return {
            "total": 0, "organic": 0, "inorganic": 0,
            "organic_pct": 0, "inorganic_pct": 0,
            "recent": [], "avg_confidence": 0
        }

    organic   = sum(1 for d in data if d["label"] == "organic")
    inorganic = total - organic
    avg_conf  = round(sum(d["confidence"] for d in data) / total, 3)

    return {
        "total":          total,
        "organic":        organic,
        "inorganic":      inorganic,
        "organic_pct":    round(organic   / total * 100, 1),
        "inorganic_pct":  round(inorganic / total * 100, 1),
        "avg_confidence": avg_conf,
        "recent":         list(reversed(data[:]))  # last 10
    }

# ── Frontend ──────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def frontend():
    return HTMLResponse("""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SmartSort — Waste Classifier</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:Arial,sans-serif;background:#f0fdf4;color:#1f2937;min-height:100vh;padding:24px}
  h1{text-align:center;font-size:26px;color:#1a2744;margin-bottom:4px}
  .subtitle{text-align:center;color:#6b7280;font-size:14px;margin-bottom:28px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;max-width:960px;margin:0 auto}
  @media(max-width:640px){.grid{grid-template-columns:1fr}}
  .card{background:white;border-radius:14px;padding:24px;box-shadow:0 2px 12px rgba(0,0,0,0.07)}
  .card h2{font-size:16px;color:#1a2744;margin-bottom:16px;padding-bottom:8px;border-bottom:2px solid #e5e7eb}
  /* Upload card */
  .upload-area{border:2px dashed #93c5fd;border-radius:10px;padding:28px;text-align:center;
    cursor:pointer;background:#eff6ff;transition:background 0.2s;margin-bottom:14px}
  .upload-area:hover{background:#dbeafe}
  .upload-area p{color:#3b82f6;font-size:14px;margin-top:8px}
  #preview{max-width:100%;max-height:180px;border-radius:8px;display:none;margin:10px auto 0}
  input[type=file]{display:none}
  .btn{width:100%;padding:13px;background:#1a2744;color:white;border:none;border-radius:9px;
    font-size:15px;cursor:pointer;transition:background 0.2s}
  .btn:hover{background:#2563eb}
  .btn:disabled{background:#9ca3af;cursor:not-allowed}
  /* Result */
  .result{margin-top:14px;padding:16px;border-radius:10px;display:none;text-align:center}
  .result.organic{background:#dcfce7;border:1.5px solid #16a34a}
  .result.inorganic{background:#fee2e2;border:1.5px solid #dc2626}
  .result h3{font-size:22px;margin-bottom:4px}
  .result.organic h3{color:#16a34a}
  .result.inorganic h3{color:#dc2626}
  .result p{font-size:13px;color:#374151}
  .spinner{text-align:center;margin-top:12px;display:none;color:#6b7280;font-size:13px}
  /* Stats */
  .stats-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px}
  .stat{background:#f9fafb;border-radius:10px;padding:14px;text-align:center}
  .stat .num{font-size:28px;font-weight:bold;color:#1a2744}
  .stat .lbl{font-size:12px;color:#6b7280;margin-top:2px}
  .stat.organic .num{color:#16a34a}
  .stat.inorganic .num{color:#dc2626}
  /* Bar */
  .bar-wrap{margin-bottom:16px}
  .bar-label{display:flex;justify-content:space-between;font-size:13px;color:#374151;margin-bottom:4px}
  .bar-bg{background:#e5e7eb;border-radius:99px;height:12px;overflow:hidden}
  .bar-fill{height:100%;border-radius:99px;transition:width 0.5s}
  .bar-fill.organic{background:#16a34a}
  .bar-fill.inorganic{background:#dc2626}
  /* Table */
  table{width:100%;border-collapse:collapse;font-size:13px}
  th{text-align:left;padding:7px 10px;background:#f3f4f6;color:#374151;font-weight:600}
  td{padding:7px 10px;border-bottom:1px solid #f3f4f6;color:#1f2937}
  .badge{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12px;font-weight:bold}
  .badge.organic{background:#dcfce7;color:#16a34a}
  .badge.inorganic{background:#fee2e2;color:#dc2626}
  .refresh-btn{background:none;border:1px solid #e5e7eb;border-radius:7px;padding:5px 12px;
    font-size:12px;color:#6b7280;cursor:pointer;float:right;margin-top:-2px}
  .refresh-btn:hover{background:#f3f4f6}
</style>
</head>
<body>
<h1>🗑️ SmartSort Waste Classifier</h1>
<p class="subtitle">Upload a waste image to classify it as Organic or Inorganic</p>

<div class="grid">
  <!-- Classifier Card -->
  <div class="card">
    <h2>📷 Classify Waste</h2>
    <div class="upload-area" onclick="document.getElementById('fileInput').click()">
      <div style="font-size:36px">📁</div>
      <p>Click to upload an image</p>
      <img id="preview"/>
    </div>
    <input type="file" id="fileInput" accept="image/*" onchange="previewImage(event)"/>
    <button class="btn" onclick="classify()" id="btn">Classify</button>
    <div class="spinner" id="spinner">⏳ Classifying...</div>
    <div class="result" id="result">
      <h3 id="resultLabel"></h3>
      <p id="resultConfidence"></p>
      <p id="resultRaw" style="font-size:12px;margin-top:4px;color:#6b7280"></p>
    </div>
  </div>

  <!-- Analytics Card -->
  <div class="card">
    <h2>📊 Analytics <button class="refresh-btn" onclick="loadAnalytics()">↻ Refresh</button></h2>
    <div class="stats-grid">
      <div class="stat"><div class="num" id="statTotal">—</div><div class="lbl">Total Inferences</div></div>
      <div class="stat"><div class="num" id="statAvgConf">—</div><div class="lbl">Avg Confidence</div></div>
      <div class="stat organic"><div class="num" id="statOrganic">—</div><div class="lbl">Organic</div></div>
      <div class="stat inorganic"><div class="num" id="statInorganic">—</div><div class="lbl">Inorganic</div></div>
    </div>
    <div class="bar-wrap">
      <div class="bar-label"><span>🌿 Organic</span><span id="orgPct">0%</span></div>
      <div class="bar-bg"><div class="bar-fill organic" id="orgBar" style="width:0%"></div></div>
    </div>
    <div class="bar-wrap">
      <div class="bar-label"><span>♻️ Inorganic</span><span id="inoPct">0%</span></div>
      <div class="bar-bg"><div class="bar-fill inorganic" id="inoBar" style="width:0%"></div></div>
    </div>
    <div style="font-size:13px;font-weight:600;color:#374151;margin-bottom:8px">Recent Inferences</div>
    <table>
      <thead><tr><th>#</th><th>Label</th><th>Confidence</th><th>Time</th></tr></thead>
      <tbody id="recentTable"><tr><td colspan="4" style="color:#9ca3af;text-align:center;padding:16px">No data yet</td></tr></tbody>
    </table>
  </div>
</div>

<script>
let selectedFile = null;

function previewImage(e) {
  selectedFile = e.target.files[0];
  if (!selectedFile) return;
  const reader = new FileReader();
  reader.onload = ev => {
    const img = document.getElementById('preview');
    img.src = ev.target.result;
    img.style.display = 'block';
  };
  reader.readAsDataURL(selectedFile);
  document.getElementById('result').style.display = 'none';
}

async function classify() {
  if (!selectedFile) { alert('Please select an image first'); return; }
  const btn = document.getElementById('btn');
  btn.disabled = true;
  document.getElementById('spinner').style.display = 'block';
  document.getElementById('result').style.display = 'none';

  const reader = new FileReader();
  reader.onload = async (e) => {
    const b64 = e.target.result.split(',')[1];
    try {
      const resp = await fetch('/classify', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({image: b64})
      });
      const data = await resp.json();
      const result = document.getElementById('result');
      result.className = 'result ' + data.label;
      result.style.display = 'block';
      document.getElementById('resultLabel').textContent =
        data.label === 'organic' ? '🌿 Organic' : '♻️ Inorganic';
      document.getElementById('resultConfidence').textContent =
        'Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
      document.getElementById('resultRaw').textContent =
        'Raw prediction: ' + data.raw_label;
      loadAnalytics();
    } catch(err) {
      alert('Error: ' + err.message);
    }
    btn.disabled = false;
    document.getElementById('spinner').style.display = 'none';
  };
  reader.readAsDataURL(selectedFile);
}

async function loadAnalytics() {
  try {
    const resp = await fetch('/analytics');
    const d = await resp.json();
    document.getElementById('statTotal').textContent    = d.total;
    document.getElementById('statOrganic').textContent  = d.organic;
    document.getElementById('statInorganic').textContent= d.inorganic;
    document.getElementById('statAvgConf').textContent  = (d.avg_confidence*100).toFixed(1)+'%';
    document.getElementById('orgPct').textContent       = d.organic_pct + '%';
    document.getElementById('inoPct').textContent       = d.inorganic_pct + '%';
    document.getElementById('orgBar').style.width       = d.organic_pct + '%';
    document.getElementById('inoBar').style.width       = d.inorganic_pct + '%';

    const tbody = document.getElementById('recentTable');
    if (d.recent.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" style="color:#9ca3af;text-align:center;padding:16px">No data yet</td></tr>';
      return;
    }
    tbody.innerHTML = d.recent.map((r, i) => `
      <tr>
        <td style="color:#9ca3af">${i+1}</td>
        <td><span class="badge ${r.label}">${r.label}</span></td>
        <td>${(r.confidence*100).toFixed(1)}%</td>
        <td style="color:#9ca3af;font-size:12px">${r.timestamp}</td>
      </tr>`).join('');
  } catch(e) { console.error(e); }
}

loadAnalytics();
setInterval(loadAnalytics, 30000); // auto refresh every 30s
</script>
</body>
</html>
""")