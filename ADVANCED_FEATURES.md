# Advanced Features Documentation

## Overview

This document describes the advanced features added to the Incident Detection System using YOLOv8. The system has been significantly enhanced with enterprise-grade capabilities including multi-camera management, advanced analytics, cloud integration, and more.

---

## Table of Contents

1. [Multi-Camera Management](#multi-camera-management)
2. [Advanced Analytics](#advanced-analytics)
3. [REST API](#rest-api)
4. [Enhanced Notifications](#enhanced-notifications)
5. [Authentication & Authorization](#authentication--authorization)
6. [Cloud Storage Integration](#cloud-storage-integration)
7. [Performance Monitoring](#performance-monitoring)
8. [Advanced Reporting](#advanced-reporting)
9. [Setup & Configuration](#setup--configuration)

---

## Multi-Camera Management

### Features

- **Grid View**: Display multiple camera feeds simultaneously in customizable grid layouts (1x1, 2x2, 3x3, 4x4, etc.)
- **Camera Database**: Persistent storage of camera configurations
- **Individual Camera Control**: Enable/disable, configure, and monitor each camera independently
- **Real-time Status**: Monitor FPS, connection status, and camera health
- **Cross-camera Tracking**: Track objects and people across multiple cameras

### Usage

```python
from multi_camera_manager import MultiCameraManager, CameraConfig

# Initialize manager
manager = MultiCameraManager(db_path="cameras.db")

# Add camera
config = CameraConfig(
    id=0,
    name="Entrance Camera",
    source="rtsp://192.168.1.100/stream",
    location="Main Entrance",
    fps=30,
    resolution=(1920, 1080),
    detection_enabled=True
)

camera_id = manager.add_camera(config)

# Start camera
manager.start_camera(camera_id)

# Start all cameras
manager.start_all_cameras()
```

### Camera Grid Widget

```python
from multi_camera_manager import CameraGridWidget

# Create grid widget
grid_widget = CameraGridWidget(manager)

# Connect to frame updates
for camera_id, stream in manager.streams.items():
    stream.frame_ready.connect(grid_widget.update_frame)
```

---

## Advanced Analytics

### Person Re-Identification

Track individuals across multiple cameras and over time using appearance-based features.

**Features:**
- Color histogram matching
- HOG-like feature extraction
- Height-based filtering
- Cross-camera tracking
- Trajectory analysis

**Usage:**

```python
from advanced_analytics import PersonReIdentification

reid = PersonReIdentification(similarity_threshold=0.7)

# Extract and identify person
feature = reid.extract_features(frame, bbox, camera_id)
person_id = reid.identify_person(feature)

# Get trajectory
trajectory = reid.get_person_trajectory(person_id)

# Get statistics
stats = reid.get_statistics()
print(f"Total persons tracked: {stats['total_persons']}")
print(f"Cross-camera tracks: {stats['cross_camera_tracks']}")
```

### Crowd Analysis

Advanced crowd counting, density estimation, and flow analysis.

**Features:**
- Real-time crowd counting
- Density calculation
- Flow direction and speed estimation
- Congestion level assessment (low, medium, high, critical)
- Heatmap generation
- Hotspot detection

**Usage:**

```python
from advanced_analytics import CrowdAnalyzer

analyzer = CrowdAnalyzer(frame_width=1920, frame_height=1080)

# Analyze crowd
detections = [(x1, y1, x2, y2), ...]  # List of bounding boxes
metrics = analyzer.analyze_crowd(detections)

print(f"Count: {metrics.count}")
print(f"Density: {metrics.density:.2%}")
print(f"Congestion: {metrics.congestion_level}")

# Update heatmap
analyzer.update_heatmap(detections)
heatmap_image = analyzer.get_heatmap_image()

# Detect hotspots
hotspots = analyzer.get_hotspots(threshold=0.7)
```

### Predictive Analytics

Forecast incident probability based on historical data.

**Features:**
- Historical data analysis
- Incident probability prediction
- Risk score calculation
- Time-based patterns
- Trend analysis

**Usage:**

```python
from advanced_analytics import PredictiveAnalytics

predictive = PredictiveAnalytics(db_path="incidents.db")

# Load historical data
predictive.load_historical_data(days=30)

# Predict incident probability
prediction = predictive.predict_incident_probability(
    incident_type="fall",
    time_window=60  # Next 60 minutes
)

print(f"Probability: {prediction['probability']:.2%}")
print(f"Expected in: {prediction['expected_time_minutes']:.1f} minutes")

# Get risk score
risk = predictive.get_risk_score(
    current_crowd_count=25,
    current_congestion='medium'
)

print(f"Risk Level: {risk['risk_level']}")
print(f"Risk Score: {risk['risk_score']:.2f}")
```

---

## REST API

Comprehensive REST API for remote access and integration.

### API Server

```bash
# Start API server
python api_server.py
# Server runs on http://0.0.0.0:8000

# Or programmatically
from api_server import run_server
run_server(host="0.0.0.0", port=8000)
```

### API Endpoints

#### Incidents

- `GET /incidents` - List incidents with filtering
- `GET /incidents/{incident_id}` - Get specific incident
- `POST /incidents` - Create new incident
- `DELETE /incidents/{incident_id}` - Delete incident

#### Cameras

- `GET /cameras` - List all cameras
- `GET /cameras/{camera_id}` - Get specific camera
- `POST /cameras` - Create new camera
- `PUT /cameras/{camera_id}/enable` - Enable/disable camera

#### Statistics

- `GET /statistics/summary?days=7` - Get summary statistics
- `GET /statistics/hourly?hours=24` - Get hourly statistics
- `POST /statistics/query` - Custom statistics query

#### System

- `GET /health` - Health check
- `GET /system/status` - System status

#### Export

- `GET /export/incidents?format=json` - Export incidents (json/csv)

### WebSocket Support

Real-time updates via WebSocket:

```javascript
// JavaScript example
const ws = new WebSocket('ws://localhost:8000/ws');

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.event === 'new_incident') {
        console.log('New incident:', data);
    }
};

// Subscribe to specific camera
ws.send(JSON.stringify({
    type: 'subscribe_camera',
    camera_id: 1
}));
```

### Python Client Example

```python
import requests

# Get incidents
response = requests.get(
    "http://localhost:8000/incidents",
    params={
        "min_confidence": 0.7,
        "incident_type": "fall",
        "limit": 50
    }
)
incidents = response.json()

# Create incident
response = requests.post(
    "http://localhost:8000/incidents",
    json={
        "type": "intrusion",
        "source": "Camera 1",
        "confidence": 0.85,
        "frame_number": 1234,
        "details": {"location": "Zone A"}
    }
)
```

---

## Enhanced Notifications

Multi-channel notification system supporting various platforms.

### Supported Channels

1. **Telegram**
2. **Discord**
3. **Email (SMTP)**
4. **SMS (Twilio)**
5. **Webhooks**
6. **Push Notifications** (planned)

### Configuration

```python
from notification_manager import NotificationManager

manager = NotificationManager()

# Configure Telegram
manager.configure_channel('telegram', {
    'enabled': True,
    'bot_token': 'YOUR_BOT_TOKEN',
    'chat_id': 'YOUR_CHAT_ID'
})

# Configure Discord
manager.configure_channel('discord', {
    'enabled': True,
    'webhook_url': 'YOUR_WEBHOOK_URL'
})

# Configure Email
manager.configure_channel('email', {
    'enabled': True,
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 587,
    'sender_email': 'alerts@yourdomain.com',
    'sender_password': 'YOUR_PASSWORD',
    'recipient_emails': ['admin@yourdomain.com']
})

# Configure SMS
manager.configure_channel('sms', {
    'enabled': True,
    'account_sid': 'YOUR_TWILIO_SID',
    'auth_token': 'YOUR_TWILIO_TOKEN',
    'from_number': '+1234567890',
    'to_numbers': ['+0987654321']
})

# Configure Webhook
manager.configure_channel('webhook', {
    'enabled': True,
    'url': 'https://your-webhook-endpoint.com/incidents',
    'method': 'POST',
    'auth_token': 'YOUR_AUTH_TOKEN'
})
```

### Sending Notifications

```python
import asyncio

# Send notification
asyncio.run(manager.send_notification(
    incident_id=123,
    incident_type="fall",
    message="Fall detected in Zone A",
    confidence=0.92,
    image_path="/path/to/incident.jpg",
    metadata={
        'location': 'Main Lobby',
        'camera': 'Camera 1',
        'priority': 'high'
    },
    channels=['telegram', 'email', 'webhook']
))
```

### Notification Features

- **Cooldown**: Prevent notification spam (default 5 minutes)
- **Rate Limiting**: Max notifications per hour (default 60)
- **Confidence Filtering**: Only notify for high-confidence detections
- **Type Filtering**: Choose which incident types trigger notifications
- **Image Attachments**: Include incident snapshots
- **Rich Formatting**: Markdown for Telegram, embeds for Discord, HTML for email

---

## Authentication & Authorization

Role-based access control (RBAC) system with JWT authentication.

### User Roles

- **Admin**: Full system access
- **Operator**: Manage cameras and view incidents
- **Analyst**: View and analyze data
- **Viewer**: Read-only access

### Usage

```python
from auth_manager import AuthManager, Role, Permission

# Initialize
auth = AuthManager(db_path="auth.db")

# Create user
user_id = auth.create_user(
    username="operator1",
    email="operator@example.com",
    password="SecurePassword123",
    role=Role.OPERATOR,
    full_name="John Doe"
)

# Authenticate
token = auth.authenticate("operator1", "SecurePassword123")

# Verify token
user_info = auth.verify_token(token)
if user_info:
    print(f"Logged in as: {user_info['username']}")
    print(f"Role: {user_info['role']}")

# Check permission
has_permission = auth.has_permission(token, Permission.MANAGE_CAMERAS)

# Change password
auth.change_password(user_id, "OldPassword", "NewPassword")

# Logout
auth.logout(token)

# Get audit log
audit_log = auth.get_audit_log(limit=100)
```

### API Integration

```python
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer

security = HTTPBearer()

def get_current_user(token: str = Depends(security)):
    user_info = auth.verify_token(token.credentials)
    if not user_info:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user_info

@app.get("/protected-endpoint")
def protected_route(user = Depends(get_current_user)):
    return {"message": f"Hello {user['username']}"}
```

---

## Cloud Storage Integration

Upload incident images and videos to cloud storage providers.

### Supported Providers

1. **AWS S3**
2. **Azure Blob Storage**
3. **Google Cloud Storage**

### Configuration

```python
from cloud_storage import CloudStorageManager

# Option 1: Load from config file
manager = CloudStorageManager(config_path="cloud_config.json")

# Option 2: Programmatic configuration
manager = CloudStorageManager()

# Configure AWS S3
manager.configure_provider('aws_s3', {
    'enabled': True,
    'bucket_name': 'incident-detection',
    'region': 'us-east-1',
    'access_key': 'YOUR_ACCESS_KEY',
    'secret_key': 'YOUR_SECRET_KEY'
})

# Configure Azure Blob Storage
manager.configure_provider('azure_blob', {
    'enabled': True,
    'account_name': 'youraccountname',
    'account_key': 'YOUR_ACCOUNT_KEY',
    'container_name': 'incidents'
})

# Configure Google Cloud Storage
manager.configure_provider('google_cloud', {
    'enabled': True,
    'bucket_name': 'incident-detection',
    'credentials_path': '/path/to/credentials.json',
    'project_id': 'your-project-id'
})
```

### Usage

```python
from datetime import datetime

# Upload incident image
remote_path = manager.upload_incident_image(
    local_path="/path/to/incident_123.jpg",
    incident_id=123,
    timestamp=datetime.now(),
    provider_name='aws_s3'  # Optional, uses default if not specified
)

# Get shareable URL
url = manager.get_incident_image_url(
    remote_path=remote_path,
    expiry_seconds=3600  # 1 hour
)

print(f"Image URL: {url}")
```

### Cloud Config JSON Example

```json
{
  "default_provider": "aws_s3",
  "providers": {
    "aws_s3": {
      "enabled": true,
      "bucket_name": "incident-detection",
      "region": "us-east-1",
      "access_key": "YOUR_ACCESS_KEY",
      "secret_key": "YOUR_SECRET_KEY"
    },
    "azure_blob": {
      "enabled": false,
      "account_name": "youraccountname",
      "account_key": "YOUR_ACCOUNT_KEY",
      "container_name": "incidents"
    }
  }
}
```

---

## Performance Monitoring

Real-time system performance tracking and health monitoring.

### Features

- CPU, Memory, Disk, Network monitoring
- GPU utilization and temperature tracking
- FPS and inference time tracking
- System health scoring
- Performance alerts
- Metrics export (JSON/CSV)

### Usage

```python
from performance_monitor import PerformanceMonitor

# Initialize
monitor = PerformanceMonitor(history_size=3600)

# Start monitoring
monitor.start_monitoring()

# Record frame processing
monitor.record_frame_processing(
    fps=30.5,
    inference_time_ms=45.2,
    total_time_ms=60.8,
    num_detections=5
)

# Get current metrics
current_metrics = monitor.collect_metrics()
print(f"CPU: {current_metrics.cpu_percent}%")
print(f"Memory: {current_metrics.memory_percent}%")
print(f"GPU: {current_metrics.gpu_utilization}%")

# Get performance stats
stats = monitor.get_performance_stats()
print(f"Average FPS: {stats.avg_fps:.2f}")
print(f"Total frames: {stats.total_frames_processed}")

# Get metrics summary
summary = monitor.get_metrics_summary(last_n_seconds=60)

# Get health score
health = monitor.get_system_health_score()
print(f"Health Status: {health['status']}")
print(f"Overall Score: {health['overall_score']:.2f}")

# Get alerts
alerts = monitor.get_alerts()
for alert in alerts:
    print(f"{alert['type']}: {alert['message']}")

# Export metrics
monitor.export_metrics("metrics.json", format='json')
monitor.export_metrics("metrics.csv", format='csv')

# Stop monitoring
monitor.stop_monitoring()
```

---

## Advanced Reporting

Generate comprehensive reports in multiple formats.

### Supported Formats

1. **PDF** - Professional reports with charts and images
2. **Excel** - Multi-sheet workbooks with statistics
3. **CSV** - Simple data export
4. **JSON** - Structured data export

### Usage

```python
from advanced_reporting import AdvancedReportGenerator
from datetime import datetime, timedelta

# Initialize
reporter = AdvancedReportGenerator(db_path="incidents.db")

# Set date range
end_date = datetime.now()
start_date = end_date - timedelta(days=7)

# Generate PDF report
reporter.generate_pdf_report(
    output_path="report.pdf",
    start_date=start_date,
    end_date=end_date,
    include_images=True,
    include_charts=True
)

# Generate Excel report
reporter.generate_excel_report(
    output_path="report.xlsx",
    start_date=start_date,
    end_date=end_date
)

# Generate CSV report
reporter.generate_csv_report(
    output_path="report.csv",
    start_date=start_date,
    end_date=end_date
)

# Generate JSON report
reporter.generate_json_report(
    output_path="report.json",
    start_date=start_date,
    end_date=end_date
)
```

### Report Contents

**PDF Reports Include:**
- Executive summary
- Statistical analysis
- Pie charts (incidents by type)
- Line charts (incidents over time)
- Detailed incident table
- Confidence statistics

**Excel Reports Include:**
- Summary sheet with statistics
- Detailed incidents sheet
- Formatted headers and styling
- Auto-adjusted column widths

---

## Setup & Configuration

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/Incident-Detection-System-using-YOLOv8.git
cd Incident-Detection-System-using-YOLOv8
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download YOLOv8 model:**
```bash
# Model will be downloaded automatically on first run
# Or manually download:
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-pose.pt
```

### Quick Start

**Run the main application:**
```bash
python incident-detection-yolo.py
```

**Start API server:**
```bash
python api_server.py
```

**Access API documentation:**
Open browser to `http://localhost:8000/docs`

### Environment Variables

Create a `.env` file:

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
SENDER_PASSWORD=your-password
RECIPIENT_EMAILS=admin@example.com,ops@example.com

# AWS S3
AWS_ACCESS_KEY=your-access-key
AWS_SECRET_KEY=your-secret-key
AWS_BUCKET_NAME=incident-detection
AWS_REGION=us-east-1

# Twilio SMS
TWILIO_ACCOUNT_SID=your-account-sid
TWILIO_AUTH_TOKEN=your-auth-token
TWILIO_FROM_NUMBER=+1234567890
TWILIO_TO_NUMBERS=+0987654321,+1122334455
```

### System Requirements

**Minimum:**
- Python 3.8+
- 8GB RAM
- 10GB free disk space
- CPU: Intel Core i5 or equivalent

**Recommended:**
- Python 3.10+
- 16GB RAM
- 50GB free disk space
- GPU: NVIDIA GTX 1060 or better (6GB VRAM)
- CUDA 11.7+

### GPU Setup

For GPU acceleration:

1. **Install NVIDIA drivers**
2. **Install CUDA Toolkit:** https://developer.nvidia.com/cuda-downloads
3. **Install PyTorch with CUDA:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

4. **Verify GPU:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```

---

## Architecture

### System Components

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

### Data Flow

1. **Capture**: Cameras capture frames
2. **Detection**: YOLOv8 processes frames
3. **Analysis**: Advanced analytics extract insights
4. **Storage**: Incidents saved to database and cloud
5. **Notification**: Alerts sent via configured channels
6. **API**: Real-time updates via WebSocket
7. **Reporting**: Generate comprehensive reports

---

## Performance Optimization Tips

1. **Use GPU**: Enable CUDA for 5-10x speed improvement
2. **Adjust Resolution**: Lower resolution = faster processing
3. **Optimize FPS**: 15-20 FPS is usually sufficient
4. **Model Selection**:
   - YOLOv8n: Fastest, least accurate
   - YOLOv8s: Balanced
   - YOLOv8m/l/x: Slower, more accurate
5. **Batch Processing**: Process multiple frames together
6. **ROI Detection**: Only analyze regions of interest
7. **Frame Skipping**: Skip frames during low activity

---

## Troubleshooting

### Common Issues

**1. GPU not detected:**
```bash
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**2. Qt platform plugin error:**
```bash
pip install PyQt6 --force-reinstall
```

**3. NVML initialization failed:**
```bash
# Install NVIDIA Management Library
pip install nvidia-ml-py3
```

**4. Notification failures:**
- Verify API tokens and credentials
- Check network connectivity
- Review notification logs

**5. Cloud storage errors:**
- Verify credentials and permissions
- Check bucket/container names
- Ensure network access to cloud provider

---

## Security Best Practices

1. **Change default admin password** immediately
2. **Use strong JWT secrets** (generate with `secrets.token_urlsafe(32)`)
3. **Enable HTTPS** for production API
4. **Restrict API access** via firewall
5. **Rotate credentials** regularly
6. **Secure cloud storage** with IAM policies
7. **Encrypt sensitive data** at rest and in transit
8. **Regular security audits** via audit logs
9. **Limit permission scope** - use least privilege
10. **Keep dependencies updated** - `pip list --outdated`

---

## Contributing

Contributions are welcome! Please read the contributing guidelines before submitting PRs.

---

## License

[Specify your license here]

---

## Support

For issues, questions, or feature requests, please open an issue on GitHub.

---

## Credits

- **YOLOv8**: Ultralytics
- **PyQt6**: Riverbank Computing
- **FastAPI**: Sebastián Ramírez
- **Original Author**: [Your Name]
- **Contributors**: [List contributors]

---

**Version**: 2.0.0
**Last Updated**: 2025-11-05
