import os
import math
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

from flask import Flask, render_template, request, jsonify, url_for, send_file
import uuid
import easyocr
import shutil
from ultralytics import YOLO
import face_recognition
import numpy as np
import requests
import cohere  # For summarization
from pdf2image import convert_from_path
from PIL import Image
from werkzeug.utils import secure_filename

# --------- CONFIG/SECRETS ---------
COHERE_API_KEY = "LXvO1WoGzvSQrQBSrqPntDyCZnYQMAK7OnNgwSs5"
GRAPHHOPPER_API_KEY = "230c7f8a-5e67-4c1c-95e1-e9d9c740b0f6"  # Replace with your GraphHopper API key

app = Flask(__name__)
app.secret_key = 'navisonic_secret'

# --------- Load AI MODELS ---------
ocr_reader = easyocr.Reader(['en'], gpu=False)
yolo_model = YOLO('yolov5s.pt')
co_client = cohere.Client(COHERE_API_KEY)

# --------- FACE RECOGNITION DB ---------
KNOWN_FACE_DIR = 'known_faces'
os.makedirs(KNOWN_FACE_DIR, exist_ok=True)

def load_known_faces():
    known = {}
    for fname in os.listdir(KNOWN_FACE_DIR):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = face_recognition.load_image_file(os.path.join(KNOWN_FACE_DIR, fname))
            encs = face_recognition.face_encodings(img)
            if encs:
                name = os.path.splitext(fname)[0]
                known[name] = encs[0]
    return known

def save_new_face(image_path, name):
    dest = os.path.join(KNOWN_FACE_DIR, f"{name.replace(' ', '_')}.jpg")
    shutil.copy(image_path, dest)

# ----- Helper: PDF to image(s) -----
def pdf_to_images(pdf_path):
    try:
        images = convert_from_path(pdf_path, dpi=200, fmt='jpeg')
        return images
    except Exception as e:
        return []

def save_temp_pil_image(pil_img):
    temp_img_path = os.path.join('tmp', str(uuid.uuid4()) + ".jpg")
    pil_img.save(temp_img_path)
    return temp_img_path

# ----- Helper: Haversine distance -----
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

# --------- PAGE ROUTES ---------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/menu')
def menu():
    return render_template('menu.html')

@app.route('/document')
def document():
    return render_template('document.html')

@app.route('/environment')
def environment():
    return render_template('environment.html')

@app.route('/face')
def face():
    return render_template('face.html')

@app.route('/gps')
def gps():
    return render_template('gps.html')

# ---------------- DOCUMENT SUMMARY ENDPOINT ----------------
ALLOWED_EXTENSIONS = {'pdf', 'doc', 'docx', 'txt'}
TMP_PATH = 'tmp'
os.makedirs(TMP_PATH, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/document-summary', methods=['POST'])
def document_summary():
    file = request.files.get("document")
    if not file or not allowed_file(file.filename):
        return jsonify(summary="Unsupported file type. Please upload a PDF, Word, or TXT document.", audiourl=None)
    filename = secure_filename(file.filename)
    temppath = os.path.join(TMP_PATH, str(uuid.uuid4()) + "_" + filename)
    file.save(temppath)
    ext = filename.rsplit('.', 1)[1].lower()
    text = ""
    try:
        if ext == "pdf":
            images = pdf_to_images(temppath)
            if images:
                pil_img = images[0]
                temp_img_path = save_temp_pil_image(pil_img)
                result = ocr_reader.readtext(temp_img_path, detail=0)
                text = "\n".join(result)
                os.remove(temp_img_path)
            else:
                text = ""
        elif ext in ("doc", "docx"):
            from docx import Document
            doc = Document(temppath)
            text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        elif ext == "txt":
            try:
                with open(temppath, "r", encoding="utf-8") as f:
                    text = f.read()
            except UnicodeDecodeError:
                with open(temppath, "r", encoding="latin1") as f:
                    text = f.read()
        else:
            os.remove(temppath)
            return jsonify(summary="Unsupported file type. Please upload a Word, PDF, or TXT file.", audiourl=None)
    except Exception as e:
        os.remove(temppath)
        return jsonify(summary=f"Error reading document: {str(e)}", audiourl=None)
    os.remove(temppath)
    if not text.strip():
        return jsonify(summary="No text found in document.", audiourl=None)
    # Summarize with Cohere Chat API and current model
    try:
        prompt = f"Summarize the following text:\n{text}"
        chat_response = co_client.chat(
            message=prompt,
            model="command-r7b-12-2024",  # Use supported model for 2025
            temperature=0.3,
            max_tokens=512
        )
        summary_text = chat_response.text.strip() if hasattr(chat_response, "text") else "No summary produced."
    except Exception as e:
        summary_text = f"Could not summarize: {str(e)}"
    return jsonify(summary=summary_text, audiourl=None)



# --------- ENVIRONMENT SCAN (YOLO REAL-TIME) ---------
@app.route('/environment-scan', methods=['POST'])
def environment_scan():
    file = request.files.get('frame')
    if not file:
        return jsonify({'error': 'No webcam frame uploaded'}), 400
    temp_path = os.path.join('tmp', str(uuid.uuid4()) + '_' + file.filename)
    os.makedirs('tmp', exist_ok=True)
    file.save(temp_path)
    results = yolo_model(temp_path)
    objs = []
    for r in results[0].boxes.data.tolist():
        class_id = int(r[5])
        label = yolo_model.names[class_id]
        objs.append(label)
    objs = list(set(objs))
    os.remove(temp_path)
    if not objs:
        description = "No objects detected."
    else:
        description = "Detected: " + ", ".join(objs)
    return jsonify({'description': description, 'audio_url': None, 'objects': objs})

# --------- FACE DETECTION & REGISTRATION ---------
@app.route('/face-detection', methods=['POST'])
def face_detection():
    file = request.files.get('face')
    if not file:
        return jsonify({'error': 'No webcam face frame uploaded'}), 400
    temp_path = os.path.join('tmp', str(uuid.uuid4()) + '_' + file.filename)
    os.makedirs('tmp', exist_ok=True)
    file.save(temp_path)
    known_faces = load_known_faces()
    img = face_recognition.load_image_file(temp_path)
    img_encs = face_recognition.face_encodings(img)
    names, unknowns = [], []
    for enc in img_encs:
        matches = face_recognition.compare_faces(list(known_faces.values()), enc, tolerance=0.48)
        if True in matches:
            names.append(list(known_faces.keys())[matches.index(True)])
        else:
            unknowns.append(enc)
    if unknowns:
        np.save(os.path.join('tmp', 'pending_embedding.npy'), unknowns[0])
        os.rename(temp_path, os.path.join('tmp', 'pending_face.jpg'))
        return jsonify({
            'faces': names,
            'unknown': True,
            'prompt_register': True,
            'register_instructions': "Unknown face found. Please speak your name to register."
        })
    else:
        result = f"Recognized faces: {', '.join(names)}." if names else "No known faces detected."
        os.remove(temp_path)
        return jsonify({'faces': result, 'audio_url': None})

@app.route('/register-face', methods=['POST'])
def register_face():
    data = request.form or request.get_json() or {}
    name = data.get('name')
    pending_img = os.path.join('tmp', 'pending_face.jpg')
    pending_emb = os.path.join('tmp', 'pending_embedding.npy')
    if not (name and os.path.exists(pending_img) and os.path.exists(pending_emb)):
        return jsonify({'error': 'Missing name or face data'}), 400
    save_new_face(pending_img, name)
    os.remove(pending_img)
    os.remove(pending_emb)
    return jsonify({'result': f"{name} registered successfully!", 'audio_url': None})

# --------- GPS NAVIGATION (GraphHopper) ---------
@app.route('/gps-navigation', methods=['POST'])
def gps_navigation():
    if not GRAPHHOPPER_API_KEY:
        return jsonify({'directions': "GraphHopper API key is missing. Please set GRAPHHOPPER_API_KEY.", 'audio_url': None})
    data = request.form or request.get_json() or {}
    start_lat = data.get('latitude')
    start_lon = data.get('longitude')
    dest = data.get('destination')
    if not (start_lat and start_lon and dest):
        return jsonify({'directions': "Missing location or destination.", 'audio_url': None})
    geo = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": dest, "format": "json"},
        headers={"User-Agent": "Navisonic/1.0"}
    ).json()
    if not geo:
        return jsonify({'directions': "Could not find destination location.", 'audio_url': None})
    try:
        dest_lat, dest_lon = float(geo[0]['lat']), float(geo[0]['lon'])
        start_lat_f = float(start_lat)
        start_lon_f = float(start_lon)
        approx_distance = haversine(start_lat_f, start_lon_f, dest_lat, dest_lon)
        if approx_distance > 6000000:
            return jsonify({'directions': "The destination is too far. The maximum supported route distance is approximately 6000 km.", 'audio_url': None})
        route_r = requests.post(
            f"https://graphhopper.com/api/1/route?key={GRAPHHOPPER_API_KEY}",
            headers={"Content-Type": "application/json"},
            json={
                "points": [
                    [start_lon_f, start_lat_f],
                    [dest_lon, dest_lat]
                ],
                "profile": "foot",
                "instructions": True,
                "points_encoded": False
            }
        )
        if route_r.status_code != 200:
            msg = f"Route API error: {route_r.status_code}\n{route_r.text}"
            return jsonify({'directions': msg, 'audio_url': None})
        route = route_r.json()
        if 'paths' not in route or not route['paths']:
            return jsonify({'directions': "No route found.", 'audio_url': None})
        steps = []
        try:
            instructions = route['paths'][0]['instructions']
            for instr in instructions:
                steps.append(f"{instr['text']} for {int(instr['distance'])} meters.")
        except (KeyError, IndexError):
            return jsonify({'directions': "No navigable route found for this start/end location.", 'audio_url': None})
        directions = " ".join(steps) if steps else "No navigable route found for this start/end location."
    except Exception as e:
        directions = f"Could not get walking directions. ({str(e)})"
    return jsonify({'directions': directions, 'audio_url': None})

# --------- REVERSE GEOCODE CURRENT LOCATION ---------
@app.route('/get-current-address', methods=['POST'])
def get_current_address():
    data = request.form or request.get_json() or {}
    lat = data.get('latitude')
    lon = data.get('longitude')
    if not (lat and lon):
        return jsonify({'address': "Missing coordinates."})
    try:
        geo = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "json"},
            headers={"User-Agent": "Navisonic/1.0"}
        ).json()
        address = geo['display_name'] if 'display_name' in geo else "Could not resolve address."
    except Exception as e:
        address = f"Could not get address. ({str(e)})"
    return jsonify({'address': address})

# --------- TTS WELCOME AUDIO ---------
@app.route('/tts')
def tts():
    audio_path = "static/welcome.mp3"
    return send_file(audio_path, mimetype="audio/mp3")

if __name__ == '__main__':
    app.run(debug=True)
