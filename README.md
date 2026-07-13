# 🚦 TrafficAI – Intelligent Traffic Management System

An AI-powered traffic management system that detects emergency vehicles from traffic videos, analyzes lane-wise traffic density, tracks vehicles in real time, and recommends lane prioritization to reduce emergency response time.

The application combines **Computer Vision**, **Deep Learning**, and **Web Technologies** to provide an interactive dashboard for monitoring and analyzing traffic conditions.

---

## 🎥 Project Demonstration

A complete demonstration of the project is available in the repository.

**Demo Video:** `project video.mp4`

The demonstration includes:

- User Registration & Login
- Video Upload
- Vehicle Detection
- Emergency Vehicle Detection
- Vehicle Tracking
- Lane-wise Traffic Analysis
- Traffic Statistics Dashboard
- Database Logging

---

# ✨ Features

- 🚑 Emergency Vehicle Detection
- 🚗 Multi-Class Vehicle Detection
- 🎥 Upload and Process Traffic Videos
- 📍 Vehicle Tracking using Norfair
- 📊 Lane-wise Traffic Density Analysis
- 🚦 Intelligent Lane Prioritization
- 👤 User Authentication System
- 🗄️ MySQL Database Integration
- 📈 Interactive Streamlit Dashboard
- 💾 Detection History Storage

---

# 🛠️ Technology Stack

### Programming Language

- Python

### Frontend

- Streamlit
- HTML
- CSS

### Computer Vision & AI

- YOLOv8
- YOLOv5
- OpenCV
- Norfair Object Tracking
- PyTorch

### Database

- MySQL

### Libraries

- NumPy
- Pandas
- Pillow
- Ultralytics
- OpenCV
- Streamlit

---

# 🧠 System Workflow

1. User logs into the application.
2. Uploads a traffic surveillance video.
3. The system detects all vehicles using YOLO.
4. Emergency vehicles are identified using a dedicated detection model.
5. Norfair tracks detected vehicles across frames.
6. Traffic density is calculated lane-wise.
7. The system recommends priority lanes for emergency vehicle movement.
8. Detection results and statistics are displayed on the dashboard and stored in the database.

---

# 📂 Project Structure

```
TrafficAI/
│
├── app.py
├── style.css
├── db.sql
├── requirements.txt
├── README.md
│
├── models/
│   ├── best_emergency_vehicle_model.pt
│   ├── yolov5s.pt
│   ├── yolov5su.pt
│   └── yolov8n.pt
│
├── assets/
│
├── sample_videos/
│
└── project video.mp4
```

---

# ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/yourusername/TrafficAI.git

cd TrafficAI
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🗄️ Database Setup

Create a MySQL database.

```sql
CREATE DATABASE traffic_flow_db;
```

Import the SQL file.

```text
db.sql
```

Update the database credentials in `app.py` if necessary.

---

# ▶️ Running the Application

```bash
streamlit run app.py
```

Open your browser and visit

```
http://localhost:8501
```

---

# 📸 Project Preview

The repository includes a complete project demonstration video showcasing:

- Login & Registration
- Dashboard
- Vehicle Detection
- Emergency Vehicle Detection
- Lane Prioritization
- Analytics

---

# 🚀 Future Improvements

- Improve emergency vehicle detection accuracy using a larger and more diverse dataset.
- Support real-time CCTV camera streams.
- Deploy the application to a cloud platform.
- Integrate GPS-based emergency vehicle location data.
- Implement automatic traffic signal control.
- Add live traffic analytics and reporting.

---

# 📌 Known Limitations

- Emergency vehicle detection performance depends on video quality and camera angle.
- Detection accuracy decreases for distant or partially occluded emergency vehicles.
- The application currently processes uploaded videos and does not support live CCTV feeds.

---

# 👨‍💻 Author

**B. Surya Vardhan Reddy**

Bachelor of Technology (Computer Science & Engineering)

Sri Venkateswara College of Engineering, Tirupati

---

# ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.