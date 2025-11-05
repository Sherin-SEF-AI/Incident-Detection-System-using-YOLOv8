"""
REST API Server with FastAPI
Remote access, WebSocket support, and integration endpoints
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends, status, File, UploadFile, BackgroundTasks
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import json
import sqlite3
import asyncio
import cv2
import numpy as np
from pathlib import Path
import base64
import io
from collections import defaultdict
import uvicorn


# Pydantic models
class IncidentBase(BaseModel):
    type: str
    source: str
    confidence: float = Field(ge=0, le=1)
    details: Optional[Dict[str, Any]] = None


class IncidentCreate(IncidentBase):
    frame_number: int


class IncidentResponse(IncidentBase):
    id: int
    timestamp: datetime
    frame_number: int
    image_path: Optional[str] = None

    class Config:
        from_attributes = True


class CameraBase(BaseModel):
    name: str
    source: str
    location: str
    enabled: bool = True


class CameraCreate(CameraBase):
    fps: int = 30
    resolution_width: int = 1920
    resolution_height: int = 1080


class CameraResponse(CameraBase):
    id: int
    fps: int
    status: str

    class Config:
        from_attributes = True


class SystemStatus(BaseModel):
    uptime_seconds: float
    active_cameras: int
    total_incidents: int
    incidents_last_hour: int
    cpu_usage: float
    memory_usage: float
    gpu_available: bool


class AlertConfig(BaseModel):
    incident_types: List[str]
    min_confidence: float = 0.5
    notification_channels: List[str]
    cooldown_minutes: int = 5


class StatisticsQuery(BaseModel):
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    incident_types: Optional[List[str]] = None
    min_confidence: Optional[float] = None


class PredictionResponse(BaseModel):
    incident_type: str
    probability: float
    confidence: float
    expected_time_minutes: Optional[float]


# Connection manager for WebSockets
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.camera_subscribers: Dict[int, List[WebSocket]] = defaultdict(list)

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        # Remove from camera subscribers
        for camera_id in list(self.camera_subscribers.keys()):
            if websocket in self.camera_subscribers[camera_id]:
                self.camera_subscribers[camera_id].remove(websocket)

    async def broadcast(self, message: dict):
        """Broadcast message to all connected clients"""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                disconnected.append(connection)

        # Remove disconnected clients
        for conn in disconnected:
            if conn in self.active_connections:
                self.active_connections.remove(conn)

    async def send_to_camera_subscribers(self, camera_id: int, message: dict):
        """Send message to subscribers of specific camera"""
        disconnected = []
        for connection in self.camera_subscribers[camera_id]:
            try:
                await connection.send_json(message)
            except:
                disconnected.append(connection)

        # Remove disconnected clients
        for conn in disconnected:
            if conn in self.camera_subscribers[camera_id]:
                self.camera_subscribers[camera_id].remove(conn)

    def subscribe_to_camera(self, camera_id: int, websocket: WebSocket):
        """Subscribe websocket to camera updates"""
        if websocket not in self.camera_subscribers[camera_id]:
            self.camera_subscribers[camera_id].append(websocket)

    def unsubscribe_from_camera(self, camera_id: int, websocket: WebSocket):
        """Unsubscribe websocket from camera updates"""
        if websocket in self.camera_subscribers[camera_id]:
            self.camera_subscribers[camera_id].remove(websocket)


# Initialize FastAPI app
app = FastAPI(
    title="Incident Detection System API",
    description="Advanced incident detection and monitoring system with multi-camera support",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connection manager
manager = ConnectionManager()

# Database path (should be configurable)
DB_PATH = "incidents.db"
CAMERA_DB_PATH = "multi_camera.db"


# Database helper functions
def get_db_connection(db_path: str = DB_PATH):
    """Get database connection"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    """Initialize database tables"""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Incidents table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            source TEXT,
            confidence REAL,
            frame_number INTEGER,
            details TEXT,
            image_path TEXT
        )
    ''')

    # API logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS api_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            endpoint TEXT,
            method TEXT,
            status_code INTEGER,
            response_time_ms REAL,
            user_agent TEXT
        )
    ''')

    conn.commit()
    conn.close()


# Initialize on startup
init_database()


# API Routes

@app.get("/", tags=["General"])
async def root():
    """API root endpoint"""
    return {
        "name": "Incident Detection System API",
        "version": "2.0.0",
        "status": "operational",
        "endpoints": {
            "incidents": "/incidents",
            "cameras": "/cameras",
            "statistics": "/statistics",
            "system": "/system/status",
            "websocket": "/ws",
            "stream": "/stream/{camera_id}"
        }
    }


@app.get("/health", tags=["General"])
async def health_check():
    """Health check endpoint"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM incidents")
        count = cursor.fetchone()[0]
        conn.close()

        return {
            "status": "healthy",
            "database": "connected",
            "total_incidents": count,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "error": str(e)}
        )


# Incident endpoints

@app.get("/incidents", response_model=List[IncidentResponse], tags=["Incidents"])
async def get_incidents(
    skip: int = 0,
    limit: int = 100,
    incident_type: Optional[str] = None,
    min_confidence: Optional[float] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """Get incidents with optional filtering"""
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM incidents WHERE 1=1"
    params = []

    if incident_type:
        query += " AND type = ?"
        params.append(incident_type)

    if min_confidence is not None:
        query += " AND confidence >= ?"
        params.append(min_confidence)

    if start_date:
        query += " AND timestamp >= ?"
        params.append(start_date)

    if end_date:
        query += " AND timestamp <= ?"
        params.append(end_date)

    query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
    params.extend([limit, skip])

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    incidents = []
    for row in rows:
        incidents.append(IncidentResponse(
            id=row['id'],
            type=row['type'],
            timestamp=datetime.fromisoformat(row['timestamp']),
            source=row['source'],
            confidence=row['confidence'],
            frame_number=row['frame_number'],
            details=json.loads(row['details']) if row['details'] else None,
            image_path=row['image_path']
        ))

    return incidents


@app.get("/incidents/{incident_id}", response_model=IncidentResponse, tags=["Incidents"])
async def get_incident(incident_id: int):
    """Get specific incident by ID"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")

    return IncidentResponse(
        id=row['id'],
        type=row['type'],
        timestamp=datetime.fromisoformat(row['timestamp']),
        source=row['source'],
        confidence=row['confidence'],
        frame_number=row['frame_number'],
        details=json.loads(row['details']) if row['details'] else None,
        image_path=row['image_path']
    )


@app.post("/incidents", response_model=IncidentResponse, tags=["Incidents"])
async def create_incident(incident: IncidentCreate, background_tasks: BackgroundTasks):
    """Create new incident"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO incidents (type, source, confidence, frame_number, details)
        VALUES (?, ?, ?, ?, ?)
    ''', (
        incident.type,
        incident.source,
        incident.confidence,
        incident.frame_number,
        json.dumps(incident.details) if incident.details else None
    ))

    incident_id = cursor.lastrowid
    conn.commit()
    conn.close()

    # Broadcast incident to WebSocket clients
    background_tasks.add_task(
        manager.broadcast,
        {
            "event": "new_incident",
            "incident_id": incident_id,
            "type": incident.type,
            "confidence": incident.confidence,
            "timestamp": datetime.now().isoformat()
        }
    )

    return IncidentResponse(
        id=incident_id,
        type=incident.type,
        timestamp=datetime.now(),
        source=incident.source,
        confidence=incident.confidence,
        frame_number=incident.frame_number,
        details=incident.details
    )


@app.delete("/incidents/{incident_id}", tags=["Incidents"])
async def delete_incident(incident_id: int):
    """Delete incident by ID"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))
    deleted_count = cursor.rowcount
    conn.commit()
    conn.close()

    if deleted_count == 0:
        raise HTTPException(status_code=404, detail="Incident not found")

    return {"message": "Incident deleted successfully", "id": incident_id}


# Camera endpoints

@app.get("/cameras", response_model=List[CameraResponse], tags=["Cameras"])
async def get_cameras():
    """Get all cameras"""
    try:
        conn = sqlite3.connect(CAMERA_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM cameras")
        rows = cursor.fetchall()
        conn.close()

        cameras = []
        for row in rows:
            cameras.append(CameraResponse(
                id=row['id'],
                name=row['name'],
                source=row['source'],
                location=row['location'],
                enabled=bool(row['enabled']),
                fps=row['fps'],
                status='active' if row['enabled'] else 'inactive'
            ))

        return cameras

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cameras/{camera_id}", response_model=CameraResponse, tags=["Cameras"])
async def get_camera(camera_id: int):
    """Get specific camera by ID"""
    try:
        conn = sqlite3.connect(CAMERA_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Camera not found")

        return CameraResponse(
            id=row['id'],
            name=row['name'],
            source=row['source'],
            location=row['location'],
            enabled=bool(row['enabled']),
            fps=row['fps'],
            status='active' if row['enabled'] else 'inactive'
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cameras", response_model=CameraResponse, tags=["Cameras"])
async def create_camera(camera: CameraCreate):
    """Create new camera"""
    try:
        conn = sqlite3.connect(CAMERA_DB_PATH)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO cameras (
                name, source, location, enabled, fps,
                resolution_width, resolution_height
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            camera.name,
            camera.source,
            camera.location,
            camera.enabled,
            camera.fps,
            camera.resolution_width,
            camera.resolution_height
        ))

        camera_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return CameraResponse(
            id=camera_id,
            name=camera.name,
            source=camera.source,
            location=camera.location,
            enabled=camera.enabled,
            fps=camera.fps,
            status='active' if camera.enabled else 'inactive'
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/cameras/{camera_id}/enable", tags=["Cameras"])
async def enable_camera(camera_id: int, enabled: bool):
    """Enable or disable camera"""
    try:
        conn = sqlite3.connect(CAMERA_DB_PATH)
        cursor = conn.cursor()

        cursor.execute(
            "UPDATE cameras SET enabled = ? WHERE id = ?",
            (enabled, camera_id)
        )

        if cursor.rowcount == 0:
            conn.close()
            raise HTTPException(status_code=404, detail="Camera not found")

        conn.commit()
        conn.close()

        return {"message": f"Camera {'enabled' if enabled else 'disabled'}", "id": camera_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Statistics endpoints

@app.get("/statistics/summary", tags=["Statistics"])
async def get_statistics_summary(days: int = 7):
    """Get statistics summary"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cutoff_date = datetime.now() - timedelta(days=days)

    # Total incidents
    cursor.execute(
        "SELECT COUNT(*) FROM incidents WHERE timestamp >= ?",
        (cutoff_date.isoformat(),)
    )
    total_incidents = cursor.fetchone()[0]

    # Incidents by type
    cursor.execute('''
        SELECT type, COUNT(*) as count
        FROM incidents
        WHERE timestamp >= ?
        GROUP BY type
        ORDER BY count DESC
    ''', (cutoff_date.isoformat(),))

    incidents_by_type = {row[0]: row[1] for row in cursor.fetchall()}

    # Average confidence
    cursor.execute(
        "SELECT AVG(confidence) FROM incidents WHERE timestamp >= ?",
        (cutoff_date.isoformat(),)
    )
    avg_confidence = cursor.fetchone()[0] or 0

    # Incidents per day
    cursor.execute('''
        SELECT DATE(timestamp) as date, COUNT(*) as count
        FROM incidents
        WHERE timestamp >= ?
        GROUP BY DATE(timestamp)
        ORDER BY date
    ''', (cutoff_date.isoformat(),))

    incidents_per_day = [
        {"date": row[0], "count": row[1]}
        for row in cursor.fetchall()
    ]

    conn.close()

    return {
        "period_days": days,
        "total_incidents": total_incidents,
        "incidents_by_type": incidents_by_type,
        "average_confidence": round(avg_confidence, 3),
        "incidents_per_day": incidents_per_day
    }


@app.get("/statistics/hourly", tags=["Statistics"])
async def get_hourly_statistics(hours: int = 24):
    """Get hourly incident statistics"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cutoff_time = datetime.now() - timedelta(hours=hours)

    cursor.execute('''
        SELECT
            strftime('%Y-%m-%d %H:00:00', timestamp) as hour,
            COUNT(*) as count,
            AVG(confidence) as avg_confidence
        FROM incidents
        WHERE timestamp >= ?
        GROUP BY strftime('%Y-%m-%d %H:00:00', timestamp)
        ORDER BY hour
    ''', (cutoff_time.isoformat(),))

    hourly_stats = [
        {
            "hour": row[0],
            "count": row[1],
            "avg_confidence": round(row[2], 3) if row[2] else 0
        }
        for row in cursor.fetchall()
    ]

    conn.close()

    return {
        "period_hours": hours,
        "hourly_statistics": hourly_stats
    }


@app.post("/statistics/query", tags=["Statistics"])
async def query_statistics(query: StatisticsQuery):
    """Query statistics with custom filters"""
    conn = get_db_connection()
    cursor = conn.cursor()

    sql = "SELECT * FROM incidents WHERE 1=1"
    params = []

    if query.start_date:
        sql += " AND timestamp >= ?"
        params.append(query.start_date.isoformat())

    if query.end_date:
        sql += " AND timestamp <= ?"
        params.append(query.end_date.isoformat())

    if query.incident_types:
        placeholders = ','.join('?' * len(query.incident_types))
        sql += f" AND type IN ({placeholders})"
        params.extend(query.incident_types)

    if query.min_confidence is not None:
        sql += " AND confidence >= ?"
        params.append(query.min_confidence)

    cursor.execute(sql, params)
    rows = cursor.fetchall()
    conn.close()

    return {
        "total_results": len(rows),
        "query_parameters": query.dict()
    }


# System endpoints

@app.get("/system/status", response_model=SystemStatus, tags=["System"])
async def get_system_status():
    """Get system status"""
    import psutil
    import torch

    # Get incident counts
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM incidents")
    total_incidents = cursor.fetchone()[0]

    one_hour_ago = datetime.now() - timedelta(hours=1)
    cursor.execute(
        "SELECT COUNT(*) FROM incidents WHERE timestamp >= ?",
        (one_hour_ago.isoformat(),)
    )
    incidents_last_hour = cursor.fetchone()[0]

    conn.close()

    # Get camera count
    try:
        conn = sqlite3.connect(CAMERA_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM cameras WHERE enabled = 1")
        active_cameras = cursor.fetchone()[0]
        conn.close()
    except:
        active_cameras = 0

    return SystemStatus(
        uptime_seconds=0,  # TODO: Track actual uptime
        active_cameras=active_cameras,
        total_incidents=total_incidents,
        incidents_last_hour=incidents_last_hour,
        cpu_usage=psutil.cpu_percent(),
        memory_usage=psutil.virtual_memory().percent,
        gpu_available=torch.cuda.is_available()
    )


# WebSocket endpoint

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await manager.connect(websocket)

    try:
        while True:
            # Receive messages from client
            data = await websocket.receive_json()

            # Handle different message types
            if data.get("type") == "subscribe_camera":
                camera_id = data.get("camera_id")
                if camera_id:
                    manager.subscribe_to_camera(camera_id, websocket)
                    await websocket.send_json({
                        "type": "subscribed",
                        "camera_id": camera_id
                    })

            elif data.get("type") == "unsubscribe_camera":
                camera_id = data.get("camera_id")
                if camera_id:
                    manager.unsubscribe_from_camera(camera_id, websocket)
                    await websocket.send_json({
                        "type": "unsubscribed",
                        "camera_id": camera_id
                    })

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.websocket("/ws/camera/{camera_id}")
async def camera_websocket(websocket: WebSocket, camera_id: int):
    """WebSocket endpoint for specific camera stream"""
    await websocket.accept()
    manager.subscribe_to_camera(camera_id, websocket)

    try:
        while True:
            # Keep connection alive
            await asyncio.sleep(1)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        manager.unsubscribe_from_camera(camera_id, websocket)


# Export endpoint

@app.get("/export/incidents", tags=["Export"])
async def export_incidents(
    format: str = "json",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """Export incidents in various formats"""
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM incidents WHERE 1=1"
    params = []

    if start_date:
        query += " AND timestamp >= ?"
        params.append(start_date)

    if end_date:
        query += " AND timestamp <= ?"
        params.append(end_date)

    query += " ORDER BY timestamp DESC"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    if format.lower() == "json":
        incidents = [dict(row) for row in rows]
        return JSONResponse(content={"incidents": incidents})

    elif format.lower() == "csv":
        import csv
        import io

        output = io.StringIO()
        writer = csv.writer(output)

        # Header
        writer.writerow(['ID', 'Type', 'Timestamp', 'Source', 'Confidence', 'Frame', 'Details'])

        # Data
        for row in rows:
            writer.writerow([
                row['id'],
                row['type'],
                row['timestamp'],
                row['source'],
                row['confidence'],
                row['frame_number'],
                row['details']
            ])

        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=incidents.csv"}
        )

    else:
        raise HTTPException(status_code=400, detail="Invalid format. Use 'json' or 'csv'")


# Prediction endpoint

@app.get("/predictions/{incident_type}", response_model=PredictionResponse, tags=["Predictions"])
async def get_prediction(incident_type: str, time_window: int = 60):
    """Get incident probability prediction"""
    # This would integrate with the predictive analytics module
    # Placeholder response
    return PredictionResponse(
        incident_type=incident_type,
        probability=0.0,
        confidence=0.0,
        expected_time_minutes=None
    )


# Run server
def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server"""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
