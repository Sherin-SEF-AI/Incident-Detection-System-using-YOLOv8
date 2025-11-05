# Advanced Incident Detection System using YOLOv8

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-orange.svg)](https://github.com/ultralytics/ultralytics)

🔍 **Enterprise-Grade Security Monitoring System with Advanced AI/ML Capabilities**

A comprehensive security monitoring application that uses computer vision, deep learning, and advanced analytics to detect and analyze security incidents in real-time. This system provides multi-camera support, cloud integration, predictive analytics, and more.

## 🎥 Demo

https://github.com/user-attachments/assets/feddf999-5ac0-4679-bde4-0400633c2432

---

## ✨ Core Features

### 🎯 Incident Detection
- **Fall Detection** - Pose-based body position analysis
- **Violence/Attack Detection** - Multi-person interaction analysis
- **Accident Detection** - Frame differential analysis
- **Intrusion Detection** - Zone-based restricted area violation
- **Loitering Detection** - Dwell time analysis
- **Abandoned Object Detection** - Background subtraction + motion analysis

### 📹 Multi-Camera Management
- **Grid View Display** - View up to 16 cameras simultaneously
- **Individual Camera Control** - Configure each camera independently
- **Real-time Status Monitoring** - FPS, health, and connection status
- **Cross-Camera Tracking** - Track objects across multiple cameras
- **Persistent Configuration** - Database-backed camera settings

### 📊 Advanced Analytics
- **Person Re-Identification** - Track individuals across cameras and time
- **Crowd Analysis** - Real-time counting, density, and flow estimation
- **Heat Mapping** - Visualize activity patterns and hotspots
- **Predictive Analytics** - ML-based incident forecasting
- **Behavior Analysis** - Anomaly detection and pattern recognition
- **3D Spatial Visualization** - Interactive 3D incident mapping

### 🔔 Multi-Channel Notifications
- **Telegram** - Instant bot notifications with images
- **Discord** - Rich embed notifications with webhooks
- **Email** - HTML formatted alerts with attachments
- **SMS** - Twilio-powered text alerts
- **Webhooks** - Custom HTTP endpoint integration
- **Cooldown & Rate Limiting** - Intelligent notification management

### 🌐 REST API & WebSocket
- **RESTful API** - Full system control via HTTP
- **Real-time WebSocket** - Live incident streaming
- **OpenAPI Documentation** - Interactive API docs at `/docs`
- **Camera Management API** - Remote camera configuration
- **Statistics API** - Query incident data programmatically
- **Export Endpoints** - JSON/CSV data export

### 🔐 Authentication & Authorization
- **Role-Based Access Control (RBAC)** - Admin, Operator, Analyst, Viewer roles
- **JWT Authentication** - Secure token-based auth
- **Session Management** - Track active sessions
- **Audit Logging** - Complete activity tracking
- **User Management** - Create, update, and manage users
- **Permission System** - Granular access control

### ☁️ Cloud Storage Integration
- **AWS S3** - Store incidents in Amazon S3
- **Azure Blob Storage** - Microsoft Azure integration
- **Google Cloud Storage** - GCS support
- **Automatic Upload** - Auto-sync incident images
- **Presigned URLs** - Secure temporary access links
- **Multi-Provider Support** - Use multiple cloud services

### 📈 Performance Monitoring
- **Real-time Metrics** - CPU, Memory, GPU, Network, Disk
- **GPU Monitoring** - NVIDIA GPU utilization and temperature
- **FPS Tracking** - Frame processing performance
- **Health Scoring** - Overall system health assessment
- **Performance Alerts** - Automatic threshold-based alerts
- **Metrics Export** - CSV/JSON export for analysis

### 📄 Advanced Reporting
- **PDF Reports** - Professional reports with charts and images
- **Excel Reports** - Multi-sheet workbooks with statistics
- **CSV Export** - Simple data export
- **JSON Export** - Structured data format
- **Custom Date Ranges** - Filter reports by time period
- **Automated Generation** - Schedule periodic reports

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Sherin-SEF-AI/Incident-Detection-System-using-YOLOv8.git
cd Incident-Detection-System-using-YOLOv8

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
# Start the main GUI application
python incident-detection-yolo.py

# Or start the API server
python api_server.py
```

### Access the API

Open your browser to:
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **System Status**: http://localhost:8000/system/status

---

## 📖 Documentation

- **[Advanced Features Guide](ADVANCED_FEATURES.md)** - Comprehensive documentation for all features
- **[API Reference](http://localhost:8000/docs)** - Interactive API documentation
- **[Configuration Guide](#configuration)** - Setup and configuration instructions

---

## 🛠️ Technology Stack

### Core Technologies
- **YOLOv8** (Ultralytics) - Object detection and pose estimation
- **PyQt6** - Desktop GUI framework
- **OpenCV** - Video processing and computer vision
- **PyTorch** - Deep learning backend

### Backend & API
- **FastAPI** - Modern REST API framework
- **SQLite** - Local database
- **WebSocket** - Real-time communication
- **JWT** - Authentication tokens

### Analytics & ML
- **scikit-learn** - Machine learning algorithms
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Matplotlib/Seaborn** - Data visualization

### Cloud & Integration
- **boto3** - AWS SDK
- **azure-storage-blob** - Azure SDK
- **google-cloud-storage** - GCS SDK
- **Twilio** - SMS service
- **Telegram Bot API** - Telegram integration

### Reporting
- **ReportLab** - PDF generation
- **openpyxl** - Excel file creation
- **python-docx** - Word document generation

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Database
DB_PATH=incidents.db
CAMERA_DB_PATH=multi_camera.db

# API
API_HOST=0.0.0.0
API_PORT=8000
JWT_SECRET=your-secret-key-here

# Telegram
TELEGRAM_BOT_TOKEN=your-bot-token
TELEGRAM_CHAT_ID=your-chat-id

# Discord
DISCORD_WEBHOOK_URL=your-webhook-url

# Email
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
SENDER_EMAIL=your-email@gmail.com
SENDER_PASSWORD=your-app-password

# AWS S3
AWS_ACCESS_KEY=your-access-key
AWS_SECRET_KEY=your-secret-key
AWS_BUCKET_NAME=incident-detection

# Twilio SMS
TWILIO_ACCOUNT_SID=your-account-sid
TWILIO_AUTH_TOKEN=your-auth-token
TWILIO_FROM_NUMBER=+1234567890
```

### Camera Configuration

Cameras can be configured via:
1. **GUI** - Camera Management dialog
2. **API** - POST /cameras endpoint
3. **Database** - Direct SQLite manipulation

---

## 📋 System Requirements

### Minimum
- Python 3.8+
- 8GB RAM
- 10GB free disk space
- Intel Core i5 or equivalent

### Recommended
- Python 3.10+
- 16GB RAM
- 50GB free disk space
- NVIDIA GPU (GTX 1060 6GB or better)
- CUDA 11.7+

### GPU Setup

For GPU acceleration:

```bash
# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## 🎯 Use Cases

### Healthcare
- Patient fall detection in hospitals and nursing homes
- Monitoring restricted areas
- Tracking patient movement patterns

### Retail
- Shoplifting detection
- Crowd management
- Queue monitoring
- Abandoned item detection

### Public Safety
- Surveillance in public spaces
- Violence detection
- Loitering monitoring
- Traffic incident detection

### Industrial
- Workplace safety monitoring
- Unauthorized access detection
- Equipment monitoring
- Perimeter security

---

## 📊 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface (PyQt6)                │
├─────────────────────────────────────────────────────────┤
│  Multi-Camera Grid  │  Analytics Dashboard  │  Controls │
└──────────┬──────────┴───────────┬────────────┴──────────┘
           │                      │
           ▼                      ▼
┌──────────────────┐    ┌────────────────────────┐
│  Camera Manager  │    │  Analytics Engine      │
│  - Grid View     │    │  - Person Re-ID        │
│  - Stream Ctrl   │    │  - Crowd Analysis      │
│  - Status Mon    │    │  - Predictive ML       │
└────────┬─────────┘    └───────────┬────────────┘
         │                          │
         ▼                          ▼
┌──────────────────────────────────────────────┐
│           Detection Core (YOLOv8)            │
│  - Object Detection                          │
│  - Pose Estimation                           │
│  - Incident Classification                   │
└───────────────────┬──────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────────────┐
│                Storage & Communication                 │
├────────────┬────────────┬────────────┬────────────────┤
│  Database  │  Cloud     │  API       │  Notifications │
│  (SQLite)  │  Storage   │  (FastAPI) │  (Multi-ch.)   │
└────────────┴────────────┴────────────┴────────────────┘
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Ultralytics** - YOLOv8 implementation
- **PyQt6** - GUI framework
- **FastAPI** - API framework
- All open-source contributors

---

## 📧 Contact

For questions, issues, or collaboration opportunities:

- **GitHub Issues**: [Open an issue](https://github.com/Sherin-SEF-AI/Incident-Detection-System-using-YOLOv8/issues)
- **LinkedIn**: [Connect with me](https://linkedin.com/in/yourprofile)

---

## 🌟 Star History

If you find this project helpful, please consider giving it a star! ⭐

---

**Version**: 2.0.0
**Last Updated**: 2025-11-05

#ComputerVision #AI #SecuritySystems #Python #ObjectDetection #YOLO #OpenCV #PyQt #DataVisualization #TechInnovation #MachineLearning #CloudComputing

