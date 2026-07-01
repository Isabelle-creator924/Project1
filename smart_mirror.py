import cv2
import ctypes
from ctypes import wintypes
import numpy as np
import asyncio
import winsound
import os
import json
import time
from contextlib import asynccontextmanager, suppress
from fastapi import FastAPI, WebSocket, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from ultralytics import YOLO

# -------------------------
# LOAD YOLOv8 POSE MODEL
# -------------------------
model = YOLO("yolov8n-pose.pt")

app = FastAPI()

# Add CORS middleware to allow requests from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

clients = []

# -------------------------
# TRACKING STATE
# -------------------------
MAX_KIDS = 10

tracks = {}  # id -> state

# id structure:
# tracks[id] = {
#   "score": int,
#   "state": "up/down",
#   "thumb_life": int,
#   "last_kpt": keypoints,
#   "name": str,
#   "last_face": np.ndarray,
#   "last_seen": float,
# }

TRACK_STALE_SECONDS = 2.5
NAMED_TRACK_STALE_SECONDS = 300.0
FACE_DATA_DIR = os.path.join(os.path.dirname(__file__), "face_data")
FACE_LABELS_PATH = os.path.join(os.path.dirname(__file__), "face_labels.json")
FACE_PROFILES_PATH = os.path.join(os.path.dirname(__file__), "face_profiles.json")
FACE_RECOGNITION_CONFIDENCE = 120

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_label_names = {}
face_name_labels = {}
face_samples = []
face_labels = []
name_to_id = {}
named_profiles = {}


def _ensure_face_data_dir():
    os.makedirs(FACE_DATA_DIR, exist_ok=True)


def _save_face_labels():
    try:
        with open(FACE_LABELS_PATH, "w", encoding="utf-8") as f:
            json.dump(face_label_names, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def _save_profile_data():
    try:
        with open(FACE_PROFILES_PATH, "w", encoding="utf-8") as f:
            json.dump(named_profiles, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def _set_profile_score(name, score):
    if not name:
        return
    named_profiles[name] = {"score": int(score)}
    _save_profile_data()


def _load_profile_data():
    global named_profiles
    if os.path.exists(FACE_PROFILES_PATH):
        try:
            with open(FACE_PROFILES_PATH, "r", encoding="utf-8") as f:
                named_profiles = json.load(f)
        except Exception:
            named_profiles = {}
    else:
        named_profiles = {}


def _get_profile_score(name):
    return int(named_profiles.get(name, {}).get("score", 0))


def _normalize_face(face_img):
    if face_img is None:
        return None
    if face_img.ndim == 3:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img
    try:
        face_gray = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_LINEAR)
    except Exception:
        return None
    return face_gray


def _retrain_face_recognizer():
    if face_samples and face_labels:
        try:
            face_recognizer.train(face_samples, np.array(face_labels, dtype=np.int32))
        except Exception:
            pass


def _get_label_for_name(name):
    if name in face_name_labels:
        return face_name_labels[name]
    used_labels = {int(k) for k in face_label_names.keys()}
    label = 1
    while label in used_labels:
        label += 1
    face_label_names[str(label)] = name
    face_name_labels[name] = label
    _save_face_labels()
    return label


def _add_face_sample_for_name(name, face_img):
    face_gray = _normalize_face(face_img)
    if face_gray is None:
        return False
    label = _get_label_for_name(name)
    label_dir = os.path.join(FACE_DATA_DIR, str(label))
    os.makedirs(label_dir, exist_ok=True)
    timestamp = int(time.time() * 1000)
    image_path = os.path.join(label_dir, f"{timestamp}.png")
    cv2.imwrite(image_path, face_gray)
    face_samples.append(face_gray)
    face_labels.append(label)
    _retrain_face_recognizer()
    return True


def _extract_face_for_track(frame, pose):
    if len(pose) < 1:
        return None

    nose = pose[0]
    if nose[0] <= 0 or nose[1] <= 0:
        return None

    h, w = frame.shape[:2]
    size = int(min(w, h) * 0.18)
    x1 = max(0, int(nose[0] - size))
    y1 = max(0, int(nose[1] - size))
    x2 = min(w, int(nose[0] + size))
    y2 = min(h, int(nose[1] + size))

    if x2 <= x1 or y2 <= y1:
        return None

    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))

    if len(faces) > 0:
        x, y, fw, fh = faces[0]
        face_roi = gray[y:y+fh, x:x+fw]
    else:
        face_roi = gray

    return _normalize_face(face_roi)


def _recognize_face(face_img):
    if not face_samples:
        return None
    face_gray = _normalize_face(face_img)
    if face_gray is None:
        return None
    try:
        label, confidence = face_recognizer.predict(face_gray)
        if confidence < FACE_RECOGNITION_CONFIDENCE:
            return face_label_names.get(str(label))
    except Exception:
        return None
    return None


def _normalize_or_restore_named_track(tid, recognized):
    if recognized:
        profile_score = _get_profile_score(recognized)
        if profile_score > tracks[tid].get('score', 0):
            tracks[tid]['score'] = profile_score
        if not tracks[tid].get('name'):
            tracks[tid]['name'] = recognized
        name_to_id[recognized] = tid


def _load_face_data():
    global face_label_names, face_name_labels, face_samples, face_labels
    _ensure_face_data_dir()
    if os.path.exists(FACE_LABELS_PATH):
        try:
            with open(FACE_LABELS_PATH, "r", encoding="utf-8") as f:
                face_label_names = json.load(f)
        except Exception:
            face_label_names = {}
    face_name_labels = {name: int(label) for label, name in face_label_names.items()}
    face_samples = []
    face_labels = []
    for label_str, name in face_label_names.items():
        label_dir = os.path.join(FACE_DATA_DIR, str(label_str))
        if not os.path.isdir(label_dir):
            continue
        for file_name in sorted(os.listdir(label_dir)):
            if not file_name.lower().endswith('.png'):
                continue
            path = os.path.join(label_dir, file_name)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            face_samples.append(img)
            face_labels.append(int(label_str))
    _retrain_face_recognizer()


_load_face_data()
_load_profile_data()

# -------------------------
# WEBSOCKET & API
# -------------------------
@app.get("/")
def serve_html():
    """Serve the leaderboard HTML page."""
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    return FileResponse(html_path, media_type="text/html")


@app.get("/counts")
def get_counts():
    """Return current jumping jack counts and recognized names for all tracked kids."""
    result = []
    for kid_id, track_data in tracks.items():
        kid_name = track_data.get("name") or f"Kid {kid_id}"
        result.append({"id": int(kid_id), "kid": kid_name, "count": track_data["score"]})
    return result


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    try:
        while True:
            await asyncio.sleep(1)
    except:
        clients.remove(websocket)


CAMERA_REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "camera_registry.json")


def _load_camera_registry():
    """Load the camera registry mapping device names to stable names."""
    try:
        if os.path.exists(CAMERA_REGISTRY_PATH):
            with open(CAMERA_REGISTRY_PATH, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _save_camera_registry(registry):
    """Save the camera registry."""
    try:
        with open(CAMERA_REGISTRY_PATH, "w") as f:
            json.dump(registry, f, indent=2)
    except Exception:
        pass


def _get_current_camera_index():
    """Return the currently selected camera index from config."""
    cfg_path = os.path.join(os.path.dirname(__file__), "camera_config.json")
    try:
        with open(cfg_path, "r") as f:
            data = json.load(f)
            if "camera_index" in data:
                return int(data["camera_index"])
    except Exception:
        pass
    return None


def _get_device_name_for_index(device_index):
    """Return a camera device name for a given index, if available."""
    device_name = f"Camera Device {device_index}"
    try:
        import wmi
        c = wmi.WMI()
        for usb in c.Win32_PnPEntity():
            if 'camera' in usb.Name.lower() or 'webcam' in usb.Name.lower():
                device_name = usb.Name
                break
    except Exception:
        pass
    return device_name


def _get_persistent_camera_name(device_index, device_name):
    """Get or create a persistent name for a camera device."""
    registry = _load_camera_registry()
    
    device_key = device_name if device_name else f"index_{device_index}"
    
    if device_key in registry:
        return registry[device_key]["stable_name"]
    
    num_known = len(registry)
    camera_names = ["Primary Camera", "Secondary Camera", "Tertiary Camera", "Quaternary Camera", 
                    "Fifth Camera", "Sixth Camera", "Seventh Camera", "Eighth Camera", "Ninth Camera"]
    stable_name = camera_names[num_known] if num_known < len(camera_names) else f"Camera {num_known + 1}"
    
    registry[device_key] = {
        "stable_name": stable_name,
        "friendly_name": "",
        "device_index": device_index,
        "device_name": device_name,
        "first_detected": time.time()
    }
    _save_camera_registry(registry)
    
    return stable_name


def _update_camera_friendly_name(device_index, device_name, friendly_name):
    """Update the persisted friendly name for a camera."""
    registry = _load_camera_registry()
    device_key = device_name if device_name else f"index_{device_index}"
    if device_key not in registry:
        _get_persistent_camera_name(device_index, device_name)
        registry = _load_camera_registry()

    registry[device_key]["friendly_name"] = str(friendly_name).strip()
    _save_camera_registry(registry)
    return registry[device_key]


def probe_cameras_detailed(max_index=8):
    """Probe available cameras and return detailed information with persistent names."""
    devices = []
    current_index = _get_current_camera_index()
    
    for i in range(max_index + 1):
        if current_index is not None and i == current_index:
            continue

        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        except Exception:
            cap = cv2.VideoCapture(i)
        
        if not cap.isOpened():
            cap.release()
            continue
        
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            
            device_name = _get_device_name_for_index(i)
            stable_name = _get_persistent_camera_name(i, device_name)
            registry = _load_camera_registry()
            device_key = device_name if device_name else f"index_{i}"
            friendly_name = registry.get(device_key, {}).get("friendly_name", "")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30
            
            devices.append({
                "index": i,
                "stable_name": stable_name,
                "friendly_name": friendly_name,
                "device_name": device_name,
                "resolution": f"{w}x{h}",
                "fps": int(fps),
                "backend": "DirectShow",
                "active": False
            })
        
        cap.release()

    if current_index is not None:
        device_name = _get_device_name_for_index(current_index)
        stable_name = _get_persistent_camera_name(current_index, device_name)
        registry = _load_camera_registry()
        device_key = device_name if device_name else f"index_{current_index}"
        friendly_name = registry.get(device_key, {}).get("friendly_name", "")

        devices.insert(0, {
            "index": current_index,
            "stable_name": stable_name,
            "friendly_name": friendly_name,
            "device_name": device_name,
            "resolution": "In use",
            "fps": 30,
            "backend": "DirectShow",
            "active": True
        })

    devices.sort(key=lambda x: (not x.get("active", False), x["stable_name"]))
    
    return devices


@app.get('/webcam-selector')
def serve_webcam_selector():
    """Serve the webcam selector HTML page."""
    html_path = os.path.join(os.path.dirname(__file__), "webcam_selector.html")
    return FileResponse(html_path, media_type="text/html")


@app.get('/api/cameras')
def get_cameras():
    """Return current camera index and available cameras with detailed information."""
    devices = probe_cameras_detailed(max_index=8)
    current_index = _get_current_camera_index()
    return {"current_camera_index": current_index, "cameras": devices}


@app.post('/api/cameras/{camera_index}/name')
async def name_camera(camera_index: int, request: Request):
    """Persist a friendly camera name."""
    try:
        body = await request.json()
        friendly_name = body.get('friendly_name')
        if friendly_name is None:
            raise HTTPException(status_code=400, detail='friendly_name is required')

        device_name = f"Camera Device {camera_index}"
        try:
            import wmi
            c = wmi.WMI()
            for usb in c.Win32_PnPEntity():
                if 'camera' in usb.Name.lower() or 'webcam' in usb.Name.lower():
                    device_name = usb.Name
                    break
        except:
            pass

        updated = _update_camera_friendly_name(camera_index, device_name, friendly_name)
        return {"status": "ok", "camera_index": camera_index, "friendly_name": updated.get('friendly_name', '')}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail='Invalid JSON')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/api/select-camera')
async def select_camera(request: Request):
    """Save the selected camera index to camera_config.json."""
    try:
        body = await request.json()
        camera_index = body.get('camera_index')
        
        if camera_index is None:
            raise HTTPException(status_code=400, detail='camera_index is required')
        
        cfg_path = os.path.join(os.path.dirname(__file__), "camera_config.json")
        with open(cfg_path, "w") as f:
            json.dump({"camera_index": int(camera_index)}, f)
        
        return {"status": "ok", "camera_index": int(camera_index)}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail='Invalid JSON')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/assign_name')
async def assign_name(request: Request):
    body = await request.json()
    kid = body.get('kid')
    name = body.get('name')

    if kid is None or name is None:
        raise HTTPException(status_code=400, detail='kid and name are required')

    try:
        kid_i = int(kid)
    except Exception:
        raise HTTPException(status_code=400, detail='invalid kid id')

    if kid_i not in tracks:
        raise HTTPException(status_code=404, detail='kid not found')

    name = str(name).strip()
    if not name:
        raise HTTPException(status_code=400, detail='name cannot be empty')

    face_img = tracks[kid_i].get('last_face')
    if face_img is None:
        raise HTTPException(status_code=422, detail='no face sample available for this kid right now')

    if not _add_face_sample_for_name(name, face_img):
        raise HTTPException(status_code=500, detail='failed to add face sample')

    tracks[kid_i]['name'] = name
    name_to_id[name] = kid_i
    _set_profile_score(name, tracks[kid_i].get('score', 0))
    return {'status': 'ok', 'kid': kid_i, 'name': name}


async def broadcast():
    while True:
        if clients:
            payload = {
                "scores": {tid: t["score"] for tid, t in tracks.items()}
            }
            for c in clients:
                await c.send_json(payload)
        await asyncio.sleep(0.2)


@app.post('/reset')
async def reset_counts(request: Request):
    """Reset counts and tracking state. Accepts JSON body `{ "kid": id }` or query `?kid=ID`.

    If no `kid` provided clears all tracked data.
    """
    kid = None
    try:
        body = await request.json()
        if isinstance(body, dict) and 'kid' in body:
            kid = body.get('kid')
    except Exception:
        # no JSON body
        pass

    if kid is None:
        # check query param
        qp = request.query_params.get('kid')
        if qp is not None:
            kid = qp

    if kid is None:
        for kid_i, state in list(tracks.items()):
            saved_name = state.get('name')
            saved_face = state.get('last_face')
            tracks[kid_i] = {"score": 0, "state": "down", "thumb_life": 0}
            if saved_name:
                tracks[kid_i]["name"] = saved_name
                _set_profile_score(saved_name, 0)
            if saved_face is not None:
                tracks[kid_i]["last_face"] = saved_face
        return {"status": "ok", "action": "cleared_all"}

    try:
        kid_i = int(kid)
    except Exception:
        raise HTTPException(status_code=400, detail='invalid kid id')

    if kid_i in tracks:
        saved_name = tracks[kid_i].get('name')
        saved_face = tracks[kid_i].get('last_face')
        tracks[kid_i] = {"score": 0, "state": "down", "thumb_life": 0}
        if saved_name:
            tracks[kid_i]["name"] = saved_name
            _set_profile_score(saved_name, 0)
        if saved_face is not None:
            tracks[kid_i]["last_face"] = saved_face
        return {"status": "ok", "action": "cleared_kid", "kid": kid_i}
    else:
        raise HTTPException(status_code=404, detail='kid not found')


# -------------------------
# JUMPING JACK DETECTION
# -------------------------
def detect_jack(kpt):
    """
    kpt: YOLO keypoints (17 points)
    """

    if len(kpt) < 17:
        return "down"

    # COCO keypoints:
    # 0 nose
    # 5 left shoulder
    # 6 right shoulder
    # 9 left wrist
    # 10 right wrist
    # 13 left knee
    # 14 right knee
    # 15 left ankle
    # 16 right ankle

    nose = kpt[0]
    ls = kpt[5]
    rs = kpt[6]
    lw = kpt[9]
    rw = kpt[10]
    la = kpt[15]
    ra = kpt[16]

    # Use wrists relative to shoulders for arms-up detection; fallback to nose if needed
    arms_up = False
    if lw[0] > 0 and rw[0] > 0 and ls[0] > 0 and rs[0] > 0:
        arms_up = lw[1] < ls[1] and rw[1] < rs[1]
    elif lw[0] > 0 and rw[0] > 0:
        arms_up = lw[1] < nose[1] and rw[1] < nose[1]

    # Use ankles for leg separation; fallback to knees when ankles are not visible
    if la[0] <= 0 or ra[0] <= 0:
        la = kpt[13]
        ra = kpt[14]

    legs_apart = la[0] > 0 and ra[0] > 0 and abs(la[0] - ra[0]) > 0.18

    return "up" if (arms_up and legs_apart) else "down"


# -------------------------
# TRACK UPDATE
# -------------------------
def draw_score_box(frame, position, score, kid_id):
    """
    Draw a styled score box at the given position (chest area).
    """
    x, y = int(position[0]), int(position[1])
    
    if x <= 0 or y <= 0:
        return
    
    # Box dimensions
    box_width = 90
    box_height = 95
    
    # Offset to position on the chest
    offset_y = -30
    
    box_x = x - box_width // 2
    box_y = y + offset_y
    
    # Draw shadow effect
    shadow_offset = 3
    cv2.rectangle(frame, (box_x + shadow_offset, box_y + shadow_offset), 
                  (box_x + box_width + shadow_offset, box_y + box_height + shadow_offset), 
                  (0, 0, 0), -1)
    
    # Draw main background box with gradient-like effect (darker bottom)
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_width, box_y + box_height), 
                  (0, 220, 130), -1)
    
    # Draw darker accent bar at bottom
    cv2.rectangle(frame, (box_x, box_y + box_height - 18), 
                  (box_x + box_width, box_y + box_height), 
                  (0, 150, 80), -1)
    
    # Draw border with glow effect
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_width, box_y + box_height), 
                  (255, 255, 0), 3)
    
    # Draw outer glow
    cv2.rectangle(frame, (box_x - 2, box_y - 2), 
                  (box_x + box_width + 2, box_y + box_height + 2), 
                  (0, 255, 255), 1)

    # Draw thumbs-up animation when score increments
    thumb_life = tracks.get(kid_id, {}).get("thumb_life", 0)
    if thumb_life > 0:
        overlay = frame.copy()
        max_life = 18
        alpha = max(0.0, min(1.0, thumb_life / max_life))
        thumb_size = int(12 + 6 * (1 - alpha))
        thumb_x = box_x + box_width - 20
        thumb_y = box_y + 18

        # Thumb base shape
        pts = np.array([
            [thumb_x, thumb_y],
            [thumb_x - thumb_size // 2, thumb_y + thumb_size],
            [thumb_x + thumb_size // 3, thumb_y + thumb_size * 2],
            [thumb_x + thumb_size, thumb_y + thumb_size],
            [thumb_x + thumb_size // 2, thumb_y]
        ], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (180, 255, 180))
        cv2.polylines(overlay, [pts], True, (0, 180, 0), 2)

        # Thumb highlight
        cv2.line(overlay, (thumb_x - thumb_size // 4, thumb_y + thumb_size // 2),
                 (thumb_x + thumb_size // 4, thumb_y + thumb_size // 2), (255, 255, 255), 1)
        cv2.line(overlay, (thumb_x - thumb_size // 5, thumb_y + thumb_size),
                 (thumb_x + thumb_size // 2, thumb_y + thumb_size), (255, 255, 255), 1)

        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        tracks[kid_id]["thumb_life"] = thumb_life - 1
    
    # Draw label text for Kid number
    label = tracks.get(kid_id, {}).get("name") or f"Kid {kid_id}"
    label_font = cv2.FONT_HERSHEY_SIMPLEX
    label_scale = 0.6
    label_thickness = 1
    label_size = cv2.getTextSize(label, label_font, label_scale, label_thickness)[0]
    label_x = box_x + (box_width - label_size[0]) // 2
    label_y = box_y + label_size[1] + 8
    
    cv2.putText(frame, label, (label_x + 1, label_y + 1), label_font, label_scale, (0, 0, 0), label_thickness + 1)
    cv2.putText(frame, label, (label_x, label_y), label_font, label_scale, (255, 255, 255), label_thickness)

    # Draw text with large font
    text = str(score)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2.5
    thickness = 4
    
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = box_x + (box_width - text_size[0]) // 2
    text_y = box_y + (box_height - 15 - text_size[1]) // 2 + text_size[1] + 12
    
    # Draw text shadow
    cv2.putText(frame, text, (text_x + 2, text_y + 2), font, font_scale, (0, 0, 0), thickness + 2)
    # Draw main text
    cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)


def draw_pose(frame, keypoints):
    """
    Draw YOLO pose keypoints with skeleton connections.
    YOLO pose has 17 keypoints in COCO format.
    """
    # Skeleton connections (COCO format)
    # Removed face connections (0-4) to avoid drawing lines on the face
    skeleton = [
        (5, 6),          # shoulders
        (5, 7), (7, 9),  # left arm
        (6, 8), (8, 10), # right arm
        (5, 11), (6, 12), # shoulders to hips
        (11, 12),        # hips
        (11, 13), (13, 15), # left leg
        (12, 14), (14, 16), # right leg
    ]
    
    # Colors for connections and keypoints
    joint_color = (0, 255, 0)   # Green for joints
    connection_color = (0, 255, 255)  # Cyan for connections
    
    # Draw connections (lines)
    for start, end in skeleton:
        if start < len(keypoints) and end < len(keypoints):
            start_pt = keypoints[start][:2].astype(int)
            end_pt = keypoints[end][:2].astype(int)
            
            # Only draw if both points are visible (have valid coordinates)
            if start_pt[0] > 0 and start_pt[1] > 0 and end_pt[0] > 0 and end_pt[1] > 0:
                cv2.line(frame, tuple(start_pt), tuple(end_pt), connection_color, 2)
    
    # Draw keypoints (circles)
    for point in keypoints:
        x, y = int(point[0]), int(point[1])
        if x > 0 and y > 0:
            cv2.circle(frame, (x, y), 5, joint_color, -1)
            cv2.circle(frame, (x, y), 5, (0, 0, 255), 1)  # Red outline


def update_tracks(results, frame):
    global tracks, name_to_id

    boxes = results[0].boxes
    keypoints = results[0].keypoints

    if boxes is None or keypoints is None:
        return

    ids = boxes.id
    if ids is None:
        return

    ids = ids.cpu().numpy().astype(int)
    kpts = keypoints.xy.cpu().numpy()

    for i, tid in enumerate(ids):
        if tid not in tracks:
            tracks[tid] = {"score": 0, "state": "down", "thumb_life": 0, "last_seen": time.time()}
        else:
            tracks[tid]["last_seen"] = time.time()

        pose = kpts[i]

        face_img = _extract_face_for_track(frame, pose)
        if face_img is not None:
            tracks[tid]['last_face'] = face_img
            recognized = _recognize_face(face_img)
            if recognized:
                existing_id = name_to_id.get(recognized)
                if existing_id is not None and existing_id != tid and existing_id in tracks:
                    existing_track = tracks.pop(existing_id)
                    tracks[tid]['score'] = max(existing_track.get('score', 0), tracks[tid].get('score', 0))
                    tracks[tid]['state'] = existing_track.get('state', 'down')
                    tracks[tid]['thumb_life'] = max(existing_track.get('thumb_life', 0), tracks[tid].get('thumb_life', 0))
                    tracks[tid]['last_face'] = face_img
                    tracks[tid]['name'] = recognized
                    name_to_id[recognized] = tid
                else:
                    tracks[tid]['name'] = recognized
                    name_to_id[recognized] = tid
                # restore named profile score if this person returns with a new ID
                profile_score = _get_profile_score(recognized)
                if profile_score > tracks[tid].get('score', 0):
                    tracks[tid]['score'] = profile_score
            elif tracks[tid].get('name'):
                name_to_id[tracks[tid]['name']] = tid

        state = detect_jack(pose)

        if tracks[tid]["state"] == "down" and state == "up":
            tracks[tid]["state"] = "up"

        elif tracks[tid]["state"] == "up" and state == "down":
            tracks[tid]["score"] += 1
            tracks[tid]["state"] = "down"
            tracks[tid]["thumb_life"] = 18
            if tracks[tid].get('name'):
                _set_profile_score(tracks[tid]['name'], tracks[tid]['score'])
            winsound.MessageBeep(winsound.MB_ICONASTERISK)

    # Remove stale anonymous tracks quickly, but keep named people around longer
    now = time.time()
    stale_ids = []
    for tid, track in tracks.items():
        age = now - track.get('last_seen', 0)
        if track.get('name'):
            if age > NAMED_TRACK_STALE_SECONDS:
                stale_ids.append(tid)
        elif age > TRACK_STALE_SECONDS:
            stale_ids.append(tid)

    for stale_id in stale_ids:
        stale_name = tracks[stale_id].get('name')
        if stale_name and name_to_id.get(stale_name) == stale_id:
            del name_to_id[stale_name]
        del tracks[stale_id]


# -------------------------
# VISION LOOP
# -------------------------

def _get_windows_monitors():
    monitors = []

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    def _callback(hMonitor, hdcMonitor, lprcMonitor, dwData):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(info)
        if ctypes.windll.user32.GetMonitorInfoW(hMonitor, ctypes.byref(info)):
            rect = info.rcMonitor
            is_primary = bool(info.dwFlags & 1)
            monitors.append({
                "left": rect.left,
                "top": rect.top,
                "right": rect.right,
                "bottom": rect.bottom,
                "width": rect.right - rect.left,
                "height": rect.bottom - rect.top,
                "is_primary": is_primary,
                "is_secondary": not is_primary,
                "name": info.szDevice,
            })
        return 1

    MonitorEnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    ctypes.windll.user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(_callback), 0)
    return monitors


def _find_target_monitor():
    monitors = _get_windows_monitors()
    if not monitors:
        return None
    portrait_secondary = [m for m in monitors if m["height"] > m["width"] and m["is_secondary"]]
    if portrait_secondary:
        return portrait_secondary[0]
    second = [m for m in monitors if m["is_secondary"]]
    return second[0] if second else monitors[0]


def _orient_frame_for_monitor(frame, monitor):
    # No rotation: keep the webcam feed in standard landscape mode.
    return frame


def _open_camera(index, width=1920, height=1080):
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    except Exception:
        cap = cv2.VideoCapture(index)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def vision():
    # Read camera selection from config if present
    def get_camera_index():
        cfg_path = os.path.join(os.path.dirname(__file__), "camera_config.json")
        try:
            with open(cfg_path, "r") as f:
                data = json.load(f)
                idx = int(data.get("camera_index", 0))
                return idx
        except Exception:
            return 0

    camera_index = get_camera_index()
    cap = _open_camera(camera_index)
    current_camera_index = camera_index
    
    window_name = "Smart Mirror YOLOv8"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    monitor = _find_target_monitor()
    if monitor:
        cv2.moveWindow(window_name, monitor["left"], monitor["top"])

    window_ready = False
    frame_count = 0

    while True:
        # Check if camera selection has changed (every 30 frames to avoid constant file reads)
        frame_count += 1
        if frame_count % 30 == 0:
            new_camera_index = get_camera_index()
            if new_camera_index != current_camera_index:
                print(f"[Camera] Switching from camera {current_camera_index} to camera {new_camera_index}")
                cap.release()
                cap = _open_camera(new_camera_index)
                current_camera_index = new_camera_index
                window_ready = False

        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        frame = _orient_frame_for_monitor(frame, monitor)

        if not window_ready:
            cv2.resizeWindow(window_name, frame.shape[1], frame.shape[0])
            window_ready = True

        # YOLOv8 tracking (ByteTrack built-in)
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        update_tracks(results, frame)

        # Draw pose keypoints and skeleton with score boxes
        if results[0].keypoints is not None and results[0].boxes.id is not None:
            keypoints = results[0].keypoints.xy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for idx, (pose, kid_id) in enumerate(zip(keypoints, ids)):
                draw_pose(frame, pose)
                
                # Draw score box at chest area (between shoulders and hips)
                if len(pose) > 12:
                    shoulder_pos = (pose[5] + pose[6]) / 2  # Average of both shoulders
                    hip_pos = (pose[11] + pose[12]) / 2  # Average of both hips
                    chest_pos = (shoulder_pos + hip_pos) / 2  # Midpoint for chest
                    score = tracks.get(kid_id, {}).get("score", 0)
                    draw_score_box(frame, chest_pos, score, kid_id)

        cv2.imshow("Smart Mirror YOLOv8", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -------------------------
# RUN
# -------------------------
if __name__ == "__main__":
    import threading

    # Start vision in background thread
    threading.Thread(target=vision, daemon=True).start()

    # Run FastAPI with broadcast task
    import uvicorn
    
    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(broadcast())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
    
    app.router.lifespan_context = lifespan
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")