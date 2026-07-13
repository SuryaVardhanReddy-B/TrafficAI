import cv2
import torch
import tempfile
import hashlib
import mysql.connector
from mysql.connector import Error
from ultralytics import YOLO 
import streamlit as st
from norfair import Detection, Tracker
from norfair.distances import mean_euclidean
import numpy as np
from pathlib import Path
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
def load_css():
    css_file = Path(__file__).parent / "assets" / "style.css"

    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


# ════════════════════════════════════════════════════════════════
#  DATABASE CONFIG  ─ change host / port / user / password here
# ════════════════════════════════════════════════════════════════
DB_CONFIG = {
    "host":     "localhost",
    "port":     3306,
    "user":     "root",
    "password": "",   # ← your MySQL password
    "database": "traffic_flow_db"
}

# ════════════════════════════════════════════════════════════════
#  DB HELPERS
# ════════════════════════════════════════════════════════════════
def get_conn():
    try:
        c = mysql.connector.connect(**DB_CONFIG)
        if c.is_connected():
            return c
    except Error as e:
        st.error(f"DB connection error: {e}")
    return None

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def db_register(full_name, username, email, phone, role, password):
    conn = get_conn()
    if not conn:
        return False, "Database connection failed."
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (full_name, username, email, phone, role, password_hash) VALUES (%s,%s,%s,%s,%s,%s)",
            (full_name, username, email, phone, role, hash_pw(password))
        )
        conn.commit()
        return True, "Registration successful!"
    except mysql.connector.IntegrityError as e:
        msg = str(e)
        if "email"    in msg: return False, "Email already registered."
        if "username" in msg: return False, "Username already taken."
        return False, f"Integrity error: {e}"
    except Error as e:
        return False, f"Database error: {e}"
    finally:
        cur.close(); conn.close()

def db_login(email, password):
    conn = get_conn()
    if not conn:
        return False, "Database connection failed."
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT id, full_name, username, email, role FROM users WHERE email=%s AND password_hash=%s",
            (email, hash_pw(password))
        )
        user = cur.fetchone()
        return (True, user) if user else (False, "Invalid email or password.")
    except Error as e:
        return False, f"Database error: {e}"
    finally:
        cur.close(); conn.close()

def db_log_prediction(user_id, lane_number, video_name,
                       emergency_detected, total_vehicles, clearance_time):
    conn = get_conn()
    if not conn: return
    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO predictions
               (user_id, lane_number, video_name, emergency_detected, total_vehicles, clearance_time)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            (user_id, lane_number, video_name, int(emergency_detected), total_vehicles, clearance_time)
        )
        conn.commit()
    except Error as e:
        print(f"[DB] log_prediction error: {e}")
    finally:
        cur.close(); conn.close()

# ════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="TrafficAI — Emergency Vehicle Detection",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)
load_css()
from pathlib import Path


# ════════════════════════════════════════════════════════════════


# # ════════════════════════════════════════════════════════════════
 #  SESSION STATE INIT
 # ════════════════════════════════════════════════════════════════
for key, default in [("logged_in", False), ("user", None), ("page", "Login")]:
        if key not in st.session_state:
            st.session_state[key] = default

# ════════════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sb-logo">
        <span>🚦 TrafficAI</span>
        <small>EMERGENCY DETECTION SYSTEM</small>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.logged_in:
        u = st.session_state.user
        st.markdown(f"""
        <div class="user-chip">
            👤 <strong>{u['full_name']}</strong><br>
            <span style="color:#94A3B8;font-size:0.78rem">{u['role']} · {u['email']}</span>
        </div>
        """, unsafe_allow_html=True)
        page = st.radio("Navigate", ["🏠 Home", "📡 Predict", "ℹ️ About"], label_visibility="collapsed")
        st.markdown("<hr style='border-color:rgba(0,229,255,0.12);margin:20px 0'>", unsafe_allow_html=True)
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.session_state.page = "Login"
            st.rerun()
    else:
        page = st.radio("Navigate", ["🔐 Login", "📝 Register", "ℹ️ About"], label_visibility="collapsed")

    st.markdown("""
    <div style="position:absolute;bottom:20px;left:0;right:0;text-align:center;
                color:rgba(148,163,184,0.4);font-size:0.7rem;letter-spacing:0.08em;">
        TrafficAI v2.0 · Powered by YOLOv8
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
#  PAGE: REGISTER
# ════════════════════════════════════════════════════════════════
if "Register" in page:
    st.markdown("""
    <div class="hero">
        <h1>📝 Create Account</h1>
        <p>Join TrafficAI and start managing intelligent traffic analysis</p>
    </div>
    """, unsafe_allow_html=True)

    col_form, col_info = st.columns([3, 2], gap="large")

    with col_form:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">REGISTRATION DETAILS</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            full_name = st.text_input(
                "Full Name",
                placeholder="John Doe",
                key="reg_full_name"
            )

        with c2:
            username = st.text_input(
                "Username",
                placeholder="johndoe99",
                key="reg_username"
            )

        email = st.text_input(
            "Email Address",
            placeholder="john@example.com",
            key="reg_email"
        )

        phone = st.text_input(
            "Phone Number",
            placeholder="+91 9876543210",
            key="reg_phone"
        )
        
        role = st.selectbox(
            "Role",
            ["Traffic Officer", "Admin", "Researcher", "Other"],
            key="reg_role"
        )

        c3, c4 = st.columns(2)

        with c3:
            password = st.text_input(
                "Password",
                type="password",
                placeholder="Min 6 characters",
                key="reg_password"
            )

        with c4:
            confirm = st.text_input(
                "Confirm Password",
                type="password",
                placeholder="Re-enter password",
                key="reg_confirm"
            )
        if st.button("🚀 Register Now", use_container_width=True):
    
            if not all([full_name, username, email, phone, password, confirm]):
                st.error("⚠️ Please fill in all fields.")
            elif len(password) < 6:
                st.error("⚠️ Password must be at least 6 characters.")
            elif password != confirm:
                st.error("⚠️ Passwords do not match.")
            else:
                ok, msg = db_register(full_name, username, email, phone, role, password)
                if ok:
                    st.success(f"✅ {msg} — You can now log in.")
                else:
                    st.error(f"❌ {msg}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_info:
        st.markdown("""
        <div class="card" style="height:100%">
            <div class="card-title">WHY TRAFFICAI?</div>
            <div style="display:flex;flex-direction:column;gap:14px">
                <div style="display:flex;align-items:flex-start;gap:12px">
                    <span style="font-size:1.5rem">🚨</span>
                    <div>
                        <strong style="color:#fff">Real-Time Emergency Detection</strong>
                        <p style="color:#94A3B8;font-size:0.82rem;margin:4px 0 0">
                            Detect ambulances, fire trucks & police vehicles instantly</p>
                    </div>
                </div>
                <div style="display:flex;align-items:flex-start;gap:12px">
                    <span style="font-size:1.5rem">📊</span>
                    <div>
                        <strong style="color:#fff">Smart Lane Prioritization</strong>
                        <p style="color:#94A3B8;font-size:0.82rem;margin:4px 0 0">
                            Automatically rank lanes for optimal clearance</p>
                    </div>
                </div>
                <div style="display:flex;align-items:flex-start;gap:12px">
                    <span style="font-size:1.5rem">🧠</span>
                    <div>
                        <strong style="color:#fff">YOLOv8 AI Engine</strong>
                        <p style="color:#94A3B8;font-size:0.82rem;margin:4px 0 0">
                            State-of-the-art object detection with Norfair tracking</p>
                    </div>
                </div>
                <div style="display:flex;align-items:flex-start;gap:12px">
                    <span style="font-size:1.5rem">💾</span>
                    <div>
                        <strong style="color:#fff">Persistent Logging</strong>
                        <p style="color:#94A3B8;font-size:0.82rem;margin:4px 0 0">
                            All predictions stored securely in MySQL</p>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
#  PAGE: LOGIN
# ════════════════════════════════════════════════════════════════
elif "Login" in page:
    st.markdown("""
    <div class="hero">
        <h1>🔐 Welcome Back</h1>
        <p>Sign in to access the Traffic Flow Optimization dashboard</p>
    </div>
    """, unsafe_allow_html=True)

    _, col_center, _ = st.columns([1.5, 2, 1.5])
    with col_center:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">SIGN IN</div>', unsafe_allow_html=True)

        email_l    = st.text_input("Email", placeholder="your@email.com", key="login_email")
        password_l = st.text_input("Password", type="password", placeholder="••••••••", key="login_pw")

        if st.button("▶ Login", use_container_width=True):
            if not email_l or not password_l:
                st.error("⚠️ Please enter both email and password.")
            else:
                ok, result = db_login(email_l, password_l)
                if ok:
                    st.session_state.logged_in = True
                    st.session_state.user = result
                    st.success(f"✅ Welcome, {result['full_name']}!")
                    st.rerun()
                else:
                    st.error(f"❌ {result}")

        st.markdown("""
        <div style="text-align:center;margin-top:16px;color:#94A3B8;font-size:0.83rem">
            Don't have an account? Switch to <strong style="color:#00E5FF">Register</strong> in the sidebar.
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
#  PAGE: ABOUT
# ════════════════════════════════════════════════════════════════
elif "About" in page:
    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About TrafficAI</h1>
        <p>Intelligent traffic flow optimization powered by deep learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="card-title">PROJECT OVERVIEW</div>
        <p style="color:#CBD5E1;line-height:1.8;font-size:0.97rem">
            <strong style="color:#fff">TrafficAI</strong> is an intelligent traffic management system designed to optimize
            traffic signal timing at intersections by detecting and prioritizing emergency vehicles in real time.
            The system analyzes live or recorded CCTV footage from up to <strong style="color:#00E5FF">4 lanes simultaneously</strong>,
            identifies vehicles using two specialized AI models, and computes optimal clearance sequences to minimize
            emergency response times and reduce overall congestion.
        </p>
        <p style="color:#CBD5E1;line-height:1.8;font-size:0.97rem;margin-top:12px">
            Built on <strong style="color:#00E5FF">YOLOv8</strong> for emergency vehicle detection and <strong style="color:#00E5FF">YOLOv8n</strong> for
            non-emergency vehicles, combined with <strong style="color:#00E5FF">Norfair multi-object tracking</strong>, the system ensures
            accurate, non-duplicate vehicle counts and provides physics-based clearance time estimates.
        </p>
    </div>

    <div class="feat-grid">
        <div class="feat-card">
            <div class="icon">🚑</div>
            <h4>Emergency Detection</h4>
            <p>Identifies Ambulances, Fire Trucks, Police Cars and Vans with >85% confidence threshold</p>
        </div>
        <div class="feat-card">
            <div class="icon">🚗</div>
            <h4>Non-Emergency Tracking</h4>
            <p>Counts and tracks cars, buses, trucks and motorcycles across all 4 lanes</p>
        </div>
        <div class="feat-card">
            <div class="icon">⏱️</div>
            <h4>Clearance Time Formula</h4>
            <p>Physics-based model using vehicle dimensions, speed, and inter-vehicle spacing</p>
        </div>
        <div class="feat-card">
            <div class="icon">🏆</div>
            <h4>Lane Prioritization</h4>
            <p>Emergency lanes always ranked first; remaining lanes sorted by clearance time</p>
        </div>
        <div class="feat-card">
            <div class="icon">💾</div>
            <h4>MySQL Logging</h4>
            <p>Every analysis run is persisted with user ID, lane data and timestamp</p>
        </div>
        <div class="feat-card">
            <div class="icon">🔐</div>
            <h4>Secure Auth</h4>
            <p>SHA-256 hashed passwords stored in MySQL with role-based access control</p>
        </div>
    </div>

    <div class="card" style="margin-top:24px">
        <div class="card-title">TECH STACK</div>
        <div style="display:flex;flex-wrap:wrap;gap:10px">
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                Python 3.10+
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                Streamlit
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                YOLOv8 (Ultralytics)
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                Norfair Tracker
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                OpenCV
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                MySQL 8.0+
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                PyTorch
            </span>
            <span style="background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.3);
                         color:#00E5FF;padding:6px 16px;border-radius:20px;font-size:0.82rem;font-weight:600">
                NumPy
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
#  PAGE: HOME (post-login landing)
# ════════════════════════════════════════════════════════════════
elif "Home" in page:
    if not st.session_state.logged_in:
        st.warning("⚠️ Please log in first.")
        st.stop()

    u = st.session_state.user
    st.markdown(f"""
    <div class="hero">
        <h1>🚦 TrafficAI Dashboard</h1>
        <p>Welcome back, <strong style="color:#00E5FF">{u['full_name']}</strong>
           &nbsp;·&nbsp; Role: <strong style="color:#FFD700">{u['role']}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    tiles = [
        ("4", "MAX LANES"),
        ("2", "AI MODELS"),
        ("85%", "CONFIDENCE"),
        ("MySQL", "DATABASE"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4], tiles):
        with col:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="val">{val}</div>
                <div class="lbl">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
        <div class="card-title">QUICK START</div>
        <p style="color:#CBD5E1;line-height:1.8">
            Head over to <strong style="color:#00E5FF">📡 Predict</strong> in the sidebar to upload up to 4 traffic
            videos and get instant emergency vehicle detection, vehicle counts, clearance times, and lane priority rankings.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
#  PAGE: PREDICT
# ════════════════════════════════════════════════════════════════
elif "Predict" in page:
    if not st.session_state.logged_in:
        st.warning("⚠️ Please log in to access the prediction module.")
        st.stop()

    st.markdown("""
    <div class="hero">
        <h1>📡 Live Prediction</h1>
        <p>Upload up to 4 lane videos for real-time emergency vehicle detection & clearance analysis</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load models (cached) ──────────────────────────────────
    @st.cache_resource(show_spinner="Loading AI models…")
    def load_models():
        em = YOLO(MODEL_DIR / "best_emergency_vehicle_model.pt")
        ne = YOLO(MODEL_DIR / "yolov8n.pt")
        return em, ne

    yolo_emergency, yolo_non_emergency = load_models()

    emergency_labels     = ['Police Car', 'Police Van', 'Fire Truck', 'Ambulance']
    non_emergency_labels = ['car', 'bus', 'truck', 'motorcycle']

    # ── FIXED: Both models now use "yolov8" branch.
    #           Emergency uses high threshold (0.85).
    #           Non-emergency uses lower threshold (0.45) so more vehicles appear.
    # ─────────────────────────────────────────────────────────────────────────────
    def create_detections(results, labels, threshold=0.45):
        """
        Parse YOLOv8 results and return a list of Norfair Detection objects.
        Only keeps detections whose class name is in our target label lists.
        """
        detections = []
        # Ultralytics always returns a list; grab the first element
        if isinstance(results, list):
            results = results[0]

        if not hasattr(results, 'boxes') or results.boxes is None:
            return detections

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < threshold:
                continue

            cls_idx = int(box.cls[0])
            # Safely look up the class name
            if isinstance(labels, dict):
                label = labels.get(cls_idx, "")
            else:
                label = labels[cls_idx] if cls_idx < len(labels) else ""

            # Only keep the vehicle classes we care about
            if label not in emergency_labels and label not in non_emergency_labels:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            centroid = np.array([[cx, cy]])

            detections.append(Detection(
                centroid,
                data={
                    "label": label,
                    "conf":  conf,
                    "box":   (x1, y1, x2, y2)
                }
            ))
        return detections

    def draw_box(frame, box, label, track_id, is_emergency):
        """Draw a bounding box + label on frame. Returns the modified frame."""
        x1, y1, x2, y2 = box

        if is_emergency:
            # Red box with filled header for emergency vehicles
            box_color  = (0, 0, 255)        # BGR red
            text_bg    = (0, 0, 200)
            text_color = (255, 255, 255)
        else:
            # Cyan/green box for normal vehicles
            box_color  = (0, 220, 110)       # BGR green-ish
            text_bg    = (0, 160, 80)
            text_color = (255, 255, 255)

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # Build label string
        label_text = f"{label} #{track_id} ({is_emergency and 'EMG' or f'{0:.0%}'})"
        # Simpler label:
        label_text = f"{label} #{track_id}"

        # Background for text
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top_left  = (x1, max(y1 - th - baseline - 6, 0))
        bot_right = (x1 + tw + 4, max(y1, th + baseline + 6))
        cv2.rectangle(frame, top_left, bot_right, text_bg, -1)

        # Text
        cv2.putText(
            frame, label_text,
            (x1 + 2, max(y1 - baseline - 2, th + 2)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA
        )

        # Draw a corner accent for emergency vehicles
        if is_emergency:
            corner = 14
            cv2.line(frame, (x1, y1), (x1 + corner, y1), (0, 100, 255), 3)
            cv2.line(frame, (x1, y1), (x1, y1 + corner), (0, 100, 255), 3)
            cv2.line(frame, (x2, y1), (x2 - corner, y1), (0, 100, 255), 3)
            cv2.line(frame, (x2, y1), (x2, y1 + corner), (0, 100, 255), 3)
            cv2.line(frame, (x1, y2), (x1 + corner, y2), (0, 100, 255), 3)
            cv2.line(frame, (x1, y2), (x1, y2 - corner), (0, 100, 255), 3)
            cv2.line(frame, (x2, y2), (x2 - corner, y2), (0, 100, 255), 3)
            cv2.line(frame, (x2, y2), (x2, y2 - corner), (0, 100, 255), 3)

        return frame

    def draw_hud(frame, lane_num, vehicle_counts, emergency_detected, frame_idx):
        """Draw a small HUD overlay in the top-right corner."""
        h, w = frame.shape[:2]
        total = sum(vehicle_counts.values())

        # Semi-transparent overlay panel
        overlay = frame.copy()
        panel_w, panel_h = 220, 100
        px, py = w - panel_w - 10, 10
        cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (10, 20, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        em_status = "EMERGENCY!" if emergency_detected else "CLEAR"
        em_color  = (0, 80, 255) if emergency_detected else (0, 200, 80)

        cv2.putText(frame, f"Lane {lane_num}",
                    (px + 8, py + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2)
        cv2.putText(frame, f"Vehicles: {total}",
                    (px + 8, py + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, em_status,
                    (px + 8, py + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, em_color, 2)
        cv2.putText(frame, f"Frame: {frame_idx}",
                    (px + 8, py + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        return frame

    # ── File uploader ─────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📤 UPLOAD VIDEOS</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload up to 4 traffic videos (mp4, mov, avi, mkv)",
        type=["mp4", "mov", "avi", "mkv"],
        accept_multiple_files=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_files:
        video_results = []

        for idx, uploaded_file in enumerate(uploaded_files[:4]):
            lane_num = idx + 1
            st.markdown(f"""
            <div class="card">
                <div class="card-title">🛣️ LANE {lane_num} — {uploaded_file.name}</div>
            </div>
            """, unsafe_allow_html=True)

            # Write upload to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            tfile.flush()

            cap = cv2.VideoCapture(tfile.name)
            if not cap.isOpened():
                st.error(f"❌ Could not open video: {uploaded_file.name}")
                continue

            stframe = st.empty()

            emergency_detected = False
            vehicle_counts = {
                'car': 0, 'bus': 0, 'truck': 0, 'motorcycle': 0,
                'Ambulance': 0, 'Fire Truck': 0, 'Police Car': 0, 'Police Van': 0
            }
            unique_ids   = {k: set() for k in vehicle_counts}
            tracker      = Tracker(distance_function="mean_euclidean", distance_threshold=50)
            frame_idx    = 0
            SKIP_FRAMES  = 2   # process every Nth frame for speed; set to 1 for every frame

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                # ── Skip frames for performance (still display every frame) ──
                if frame_idx % SKIP_FRAMES != 0:
                    # Still draw last known boxes by re-using tracker state
                    annotated = frame.copy()
                    annotated = draw_hud(annotated, lane_num, vehicle_counts,
                                         emergency_detected, frame_idx)
                    stframe.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB", use_container_width=True
                    )
                    continue

                # ── Run both YOLO models ──────────────────────────────────
                em_results = yolo_emergency(frame, verbose=True)
                ne_results = yolo_non_emergency(frame, verbose=True)

                # ── FIX 1: Both models use unified YOLOv8 parsing ─────────
                # ── FIX 2: Emergency threshold 0.85, non-emergency 0.45 ───
                em_detections = create_detections(
                    em_results, yolo_emergency.names, threshold=0.85
                )
                ne_detections = create_detections(
                    ne_results, yolo_non_emergency.names, threshold=0.45
                )

                all_detections = em_detections + ne_detections

                # ── Update Norfair tracker ────────────────────────────────
                tracked_objects = tracker.update(detections=all_detections)

                # ── Annotate frame ────────────────────────────────────────
                annotated = frame.copy()

                for obj in tracked_objects:
                    if obj.last_detection is None:
                        continue

                    label    = obj.last_detection.data["label"]
                    box      = obj.last_detection.data["box"]
                    track_id = obj.id
                    is_em    = label in emergency_labels

                    # Count unique vehicles
                    if label in vehicle_counts and track_id not in unique_ids[label]:
                        unique_ids[label].add(track_id)
                        vehicle_counts[label] += 1
                        if is_em:
                            emergency_detected = True

                    # Draw bounding box on the frame
                    annotated = draw_box(annotated, box, label, track_id, is_em)

                # Draw HUD overlay
                annotated = draw_hud(annotated, lane_num, vehicle_counts,
                                     emergency_detected, frame_idx)

                # Display the annotated frame in Streamlit
                stframe.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True
                )

            cap.release()

            # ── Clearance time formulas ───────────────────────────────────
            def T(count, length, divisor):
                n = max(count, 1)
                return ((n * length) * (n - 1) * 0.3 / divisor) + (n * 0.5)

            clearance = (
                T(vehicle_counts['bus'],        10.5, 3) +
                T(vehicle_counts['car'],         4.5, 4) +
                T(vehicle_counts['truck'],       11,  3) +
                T(vehicle_counts['motorcycle'],   2,  7) +
                T(vehicle_counts['Ambulance'],   6.5, 7) +
                T(vehicle_counts['Fire Truck'],  12,  4) +
                T(vehicle_counts['Police Car'],   5,  7) +
                T(vehicle_counts['Police Van'],  6.5, 6)
            )

            # ── Log to MySQL ──────────────────────────────────────────────
            db_log_prediction(
                st.session_state.user['id'], lane_num, uploaded_file.name,
                emergency_detected, sum(vehicle_counts.values()), clearance
            )

            video_results.append({
                "video_name":       uploaded_file.name,
                "lane_number":      lane_num,
                "emergency_status": "Yes" if emergency_detected else "No",
                "vehicle_counts":   vehicle_counts,
                "clearance_time":   clearance
            })

            # ── Per-lane metrics ──────────────────────────────────────────
            em_color = "#FF4500" if emergency_detected else "#10B981"
            em_icon  = "🚨" if emergency_detected else "✅"
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"""
                <div class="metric-tile">
                    <div class="val" style="color:{em_color}">{em_icon} {'YES' if emergency_detected else 'NO'}</div>
                    <div class="lbl">Emergency Detected</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-tile">
                    <div class="val">{sum(vehicle_counts.values())}</div>
                    <div class="lbl">Total Vehicles</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-tile">
                    <div class="val">{clearance:.1f}s</div>
                    <div class="lbl">Clearance Time</div>
                </div>""", unsafe_allow_html=True)

            # ── Vehicle breakdown ─────────────────────────────────────────
            with st.expander("🔍 Vehicle Breakdown"):
                cols = st.columns(4)
                for i, (vtype, cnt) in enumerate(vehicle_counts.items()):
                    with cols[i % 4]:
                        st.markdown(f"""
                        <div style="text-align:center;background:rgba(0,229,255,0.05);
                                    border:1px solid rgba(0,229,255,0.15);border-radius:8px;padding:12px">
                            <div style="font-family:'Rajdhani',sans-serif;font-size:1.6rem;
                                        color:#00E5FF;font-weight:700">{cnt}</div>
                            <div style="font-size:0.75rem;color:#94A3B8;text-transform:uppercase;
                                        letter-spacing:0.06em">{vtype}</div>
                        </div>""", unsafe_allow_html=True)

        # ── Priority Section ──────────────────────────────────────────────
        if video_results:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""
            <div class="card">
                <div class="card-title">🏆 LANE CLEARANCE PRIORITY</div>
            </div>
            """, unsafe_allow_html=True)

            sorted_results = sorted(
                video_results,
                key=lambda x: (
                    x['emergency_status'] == "No",
                    x['clearance_time'] if x['emergency_status'] == "Yes"
                    else -x['clearance_time']
                )
            )

            rank_colors = ["#FFD700", "#C0C0C0", "#CD7F32", "#94A3B8"]
            for priority, result in enumerate(sorted_results, start=1):
                badge_cls = "badge-em" if result['emergency_status'] == "Yes" else "badge-ok"
                badge_txt = "🚨 EMERGENCY" if result['emergency_status'] == "Yes" else "✅ CLEAR"
                rcolor    = rank_colors[priority - 1] if priority <= 4 else "#94A3B8"
                st.markdown(f"""
                <div class="lane-badge">
                    <div class="rank" style="color:{rcolor}">#{priority}</div>
                    <div class="info">
                        <strong>Lane {result['lane_number']} — {result['video_name']}</strong><br>
                        <span>Clearance: {result['clearance_time']:.2f}s
                              &nbsp;·&nbsp; Vehicles: {sum(result['vehicle_counts'].values())}</span>
                    </div>
                    <div class="{badge_cls}">{badge_txt}</div>
                </div>
                """, unsafe_allow_html=True)