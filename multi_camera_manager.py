"""
Multi-Camera Management System
Advanced camera management with grid view, switching, and synchronization
"""

import cv2
import numpy as np
import threading
import queue
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from PyQt6.QtCore import QThread, pyqtSignal, QMutex, QTimer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton,
    QLabel, QComboBox, QGroupBox, QTableWidget, QTableWidgetItem,
    QDialog, QLineEdit, QSpinBox, QCheckBox, QMessageBox, QFrame,
    QScrollArea, QSplitter, QTabWidget
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt
import sqlite3
import json


@dataclass
class CameraConfig:
    """Camera configuration dataclass"""
    id: int
    name: str
    source: str  # URL, file path, or device index
    location: str
    enabled: bool = True
    fps: int = 30
    resolution: Tuple[int, int] = (1920, 1080)
    detection_enabled: bool = True
    recording_enabled: bool = False
    analytics_enabled: bool = True
    position: Tuple[int, int] = (0, 0)  # Grid position
    zones: List[Dict] = None  # Detection zones
    metadata: Dict = None


class CameraStream(QThread):
    """Individual camera stream handler"""
    frame_ready = pyqtSignal(int, np.ndarray, dict)  # camera_id, frame, metadata
    status_changed = pyqtSignal(int, str)  # camera_id, status
    error_occurred = pyqtSignal(int, str)  # camera_id, error

    def __init__(self, config: CameraConfig):
        super().__init__()
        self.config = config
        self.running = False
        self.paused = False
        self.cap = None
        self.frame_count = 0
        self.fps_counter = deque(maxlen=30)
        self.last_frame_time = datetime.now()
        self.mutex = QMutex()

    def run(self):
        """Run camera stream"""
        self.running = True
        self.status_changed.emit(self.config.id, "Connecting...")

        try:
            # Open camera source
            if self.config.source.isdigit():
                self.cap = cv2.VideoCapture(int(self.config.source))
            else:
                self.cap = cv2.VideoCapture(self.config.source)

            if not self.cap.isOpened():
                self.error_occurred.emit(self.config.id, "Failed to open camera source")
                return

            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution[1])
            self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

            self.status_changed.emit(self.config.id, "Running")

            while self.running:
                if self.paused:
                    self.msleep(100)
                    continue

                ret, frame = self.cap.read()
                if not ret:
                    if self.config.source.endswith(('.mp4', '.avi', '.mov')):
                        # Loop video files
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        self.error_occurred.emit(self.config.id, "Failed to read frame")
                        break

                # Calculate FPS
                now = datetime.now()
                frame_time = (now - self.last_frame_time).total_seconds()
                if frame_time > 0:
                    self.fps_counter.append(1.0 / frame_time)
                self.last_frame_time = now

                # Prepare metadata
                metadata = {
                    'camera_id': self.config.id,
                    'camera_name': self.config.name,
                    'frame_number': self.frame_count,
                    'timestamp': now.isoformat(),
                    'fps': np.mean(self.fps_counter) if self.fps_counter else 0,
                    'resolution': frame.shape[:2]
                }

                # Emit frame
                self.frame_ready.emit(self.config.id, frame.copy(), metadata)
                self.frame_count += 1

        except Exception as e:
            self.error_occurred.emit(self.config.id, str(e))
        finally:
            if self.cap:
                self.cap.release()
            self.status_changed.emit(self.config.id, "Stopped")

    def stop(self):
        """Stop camera stream"""
        self.running = False

    def pause(self):
        """Pause camera stream"""
        self.paused = True

    def resume(self):
        """Resume camera stream"""
        self.paused = False


class MultiCameraManager:
    """Manage multiple camera streams"""

    def __init__(self, db_path: str = None):
        self.cameras: Dict[int, CameraConfig] = {}
        self.streams: Dict[int, CameraStream] = {}
        self.db_path = db_path or "multi_camera.db"
        self.frame_buffer: Dict[int, deque] = {}
        self.init_database()

    def init_database(self):
        """Initialize database for camera configurations"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS cameras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                source TEXT NOT NULL,
                location TEXT,
                enabled BOOLEAN DEFAULT 1,
                fps INTEGER DEFAULT 30,
                resolution_width INTEGER DEFAULT 1920,
                resolution_height INTEGER DEFAULT 1080,
                detection_enabled BOOLEAN DEFAULT 1,
                recording_enabled BOOLEAN DEFAULT 0,
                analytics_enabled BOOLEAN DEFAULT 1,
                position_x INTEGER DEFAULT 0,
                position_y INTEGER DEFAULT 0,
                zones TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS camera_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id INTEGER,
                event_type TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                details TEXT,
                FOREIGN KEY (camera_id) REFERENCES cameras (id)
            )
        ''')

        conn.commit()
        conn.close()

    def add_camera(self, config: CameraConfig) -> int:
        """Add a new camera"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO cameras (
                name, source, location, enabled, fps,
                resolution_width, resolution_height,
                detection_enabled, recording_enabled, analytics_enabled,
                position_x, position_y, zones, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            config.name, config.source, config.location, config.enabled,
            config.fps, config.resolution[0], config.resolution[1],
            config.detection_enabled, config.recording_enabled,
            config.analytics_enabled, config.position[0], config.position[1],
            json.dumps(config.zones) if config.zones else None,
            json.dumps(config.metadata) if config.metadata else None
        ))

        camera_id = cursor.lastrowid
        conn.commit()
        conn.close()

        config.id = camera_id
        self.cameras[camera_id] = config
        self.frame_buffer[camera_id] = deque(maxlen=100)

        return camera_id

    def remove_camera(self, camera_id: int):
        """Remove a camera"""
        if camera_id in self.streams:
            self.stop_camera(camera_id)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM cameras WHERE id = ?', (camera_id,))
        conn.commit()
        conn.close()

        if camera_id in self.cameras:
            del self.cameras[camera_id]
        if camera_id in self.frame_buffer:
            del self.frame_buffer[camera_id]

    def update_camera(self, camera_id: int, config: CameraConfig):
        """Update camera configuration"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            UPDATE cameras SET
                name = ?, source = ?, location = ?, enabled = ?,
                fps = ?, resolution_width = ?, resolution_height = ?,
                detection_enabled = ?, recording_enabled = ?,
                analytics_enabled = ?, position_x = ?, position_y = ?,
                zones = ?, metadata = ?
            WHERE id = ?
        ''', (
            config.name, config.source, config.location, config.enabled,
            config.fps, config.resolution[0], config.resolution[1],
            config.detection_enabled, config.recording_enabled,
            config.analytics_enabled, config.position[0], config.position[1],
            json.dumps(config.zones) if config.zones else None,
            json.dumps(config.metadata) if config.metadata else None,
            camera_id
        ))

        conn.commit()
        conn.close()

        self.cameras[camera_id] = config

    def load_cameras(self):
        """Load cameras from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM cameras')
        rows = cursor.fetchall()

        for row in rows:
            config = CameraConfig(
                id=row[0],
                name=row[1],
                source=row[2],
                location=row[3],
                enabled=bool(row[4]),
                fps=row[5],
                resolution=(row[6], row[7]),
                detection_enabled=bool(row[8]),
                recording_enabled=bool(row[9]),
                analytics_enabled=bool(row[10]),
                position=(row[11], row[12]),
                zones=json.loads(row[13]) if row[13] else None,
                metadata=json.loads(row[14]) if row[14] else None
            )
            self.cameras[config.id] = config
            self.frame_buffer[config.id] = deque(maxlen=100)

        conn.close()
        return len(self.cameras)

    def start_camera(self, camera_id: int):
        """Start a camera stream"""
        if camera_id not in self.cameras:
            return False

        if camera_id in self.streams:
            return True  # Already running

        config = self.cameras[camera_id]
        stream = CameraStream(config)
        self.streams[camera_id] = stream
        stream.start()

        return True

    def stop_camera(self, camera_id: int):
        """Stop a camera stream"""
        if camera_id in self.streams:
            self.streams[camera_id].stop()
            self.streams[camera_id].wait()
            del self.streams[camera_id]

    def start_all_cameras(self):
        """Start all enabled cameras"""
        for camera_id, config in self.cameras.items():
            if config.enabled:
                self.start_camera(camera_id)

    def stop_all_cameras(self):
        """Stop all cameras"""
        for camera_id in list(self.streams.keys()):
            self.stop_camera(camera_id)

    def get_camera_status(self, camera_id: int) -> str:
        """Get camera status"""
        if camera_id not in self.cameras:
            return "Unknown"
        if camera_id not in self.streams:
            return "Stopped"
        return "Running" if self.streams[camera_id].running else "Stopped"

    def log_event(self, camera_id: int, event_type: str, details: str):
        """Log camera event"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO camera_events (camera_id, event_type, details)
            VALUES (?, ?, ?)
        ''', (camera_id, event_type, details))

        conn.commit()
        conn.close()


class CameraGridWidget(QWidget):
    """Grid view for multiple cameras"""

    camera_selected = pyqtSignal(int)  # camera_id

    def __init__(self, manager: MultiCameraManager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.grid_size = (2, 2)  # Default 2x2 grid
        self.camera_labels: Dict[int, QLabel] = {}
        self.camera_info_labels: Dict[int, QLabel] = {}
        self.init_ui()

    def init_ui(self):
        """Initialize UI"""
        layout = QVBoxLayout()

        # Control bar
        control_layout = QHBoxLayout()

        self.grid_size_combo = QComboBox()
        self.grid_size_combo.addItems(['1x1', '2x2', '3x3', '4x4', '2x3', '3x4'])
        self.grid_size_combo.setCurrentText('2x2')
        self.grid_size_combo.currentTextChanged.connect(self.change_grid_size)

        control_layout.addWidget(QLabel("Grid Size:"))
        control_layout.addWidget(self.grid_size_combo)
        control_layout.addStretch()

        self.start_all_btn = QPushButton("Start All")
        self.stop_all_btn = QPushButton("Stop All")

        self.start_all_btn.clicked.connect(self.start_all_cameras)
        self.stop_all_btn.clicked.connect(self.stop_all_cameras)

        control_layout.addWidget(self.start_all_btn)
        control_layout.addWidget(self.stop_all_btn)

        layout.addLayout(control_layout)

        # Grid area
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout()
        self.grid_widget.setLayout(self.grid_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidget(self.grid_widget)
        scroll_area.setWidgetResizable(True)

        layout.addWidget(scroll_area)

        self.setLayout(layout)
        self.update_grid()

    def change_grid_size(self, size_text: str):
        """Change grid size"""
        rows, cols = map(int, size_text.split('x'))
        self.grid_size = (rows, cols)
        self.update_grid()

    def update_grid(self):
        """Update camera grid"""
        # Clear existing grid
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.camera_labels.clear()
        self.camera_info_labels.clear()

        # Add cameras to grid
        cameras = list(self.manager.cameras.values())
        rows, cols = self.grid_size

        for idx, camera in enumerate(cameras[:rows * cols]):
            row = idx // cols
            col = idx % cols

            # Create camera cell
            cell_widget = QFrame()
            cell_widget.setFrameStyle(QFrame.Shape.Box | QFrame.Shadow.Raised)
            cell_layout = QVBoxLayout()

            # Camera name
            name_label = QLabel(f"{camera.name}")
            name_label.setStyleSheet("font-weight: bold; background-color: #2c3e50; color: white; padding: 5px;")
            cell_layout.addWidget(name_label)

            # Video display
            video_label = QLabel()
            video_label.setMinimumSize(320, 240)
            video_label.setStyleSheet("background-color: black; border: 2px solid #34495e;")
            video_label.setScaledContents(True)
            video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            video_label.mousePressEvent = lambda e, cid=camera.id: self.camera_selected.emit(cid)

            self.camera_labels[camera.id] = video_label
            cell_layout.addWidget(video_label)

            # Info label
            info_label = QLabel(f"Location: {camera.location}\nStatus: Stopped")
            info_label.setStyleSheet("font-size: 10px; padding: 3px; background-color: #ecf0f1;")
            self.camera_info_labels[camera.id] = info_label
            cell_layout.addWidget(info_label)

            cell_widget.setLayout(cell_layout)
            self.grid_layout.addWidget(cell_widget, row, col)

    def update_frame(self, camera_id: int, frame: np.ndarray, metadata: dict):
        """Update camera frame"""
        if camera_id not in self.camera_labels:
            return

        # Convert frame to QPixmap
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        self.camera_labels[camera_id].setPixmap(QPixmap.fromImage(qt_image))

        # Update info
        if camera_id in self.camera_info_labels:
            fps = metadata.get('fps', 0)
            status = f"Location: {self.manager.cameras[camera_id].location}\n"
            status += f"FPS: {fps:.1f} | Frame: {metadata.get('frame_number', 0)}"
            self.camera_info_labels[camera_id].setText(status)

    def start_all_cameras(self):
        """Start all cameras"""
        self.manager.start_all_cameras()

    def stop_all_cameras(self):
        """Stop all cameras"""
        self.manager.stop_all_cameras()


class CameraManagementDialog(QDialog):
    """Dialog for managing cameras"""

    def __init__(self, manager: MultiCameraManager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.setWindowTitle("Camera Management")
        self.setMinimumSize(800, 600)
        self.init_ui()
        self.load_cameras()

    def init_ui(self):
        """Initialize UI"""
        layout = QVBoxLayout()

        # Camera table
        self.camera_table = QTableWidget()
        self.camera_table.setColumnCount(7)
        self.camera_table.setHorizontalHeaderLabels([
            'ID', 'Name', 'Source', 'Location', 'Status', 'FPS', 'Actions'
        ])
        self.camera_table.horizontalHeader().setStretchLastSection(True)

        layout.addWidget(self.camera_table)

        # Buttons
        button_layout = QHBoxLayout()

        add_btn = QPushButton("Add Camera")
        edit_btn = QPushButton("Edit Camera")
        remove_btn = QPushButton("Remove Camera")

        add_btn.clicked.connect(self.add_camera)
        edit_btn.clicked.connect(self.edit_camera)
        remove_btn.clicked.connect(self.remove_camera)

        button_layout.addWidget(add_btn)
        button_layout.addWidget(edit_btn)
        button_layout.addWidget(remove_btn)
        button_layout.addStretch()

        layout.addLayout(button_layout)

        self.setLayout(layout)

    def load_cameras(self):
        """Load cameras into table"""
        self.camera_table.setRowCount(0)

        for camera_id, camera in self.manager.cameras.items():
            row = self.camera_table.rowCount()
            self.camera_table.insertRow(row)

            self.camera_table.setItem(row, 0, QTableWidgetItem(str(camera.id)))
            self.camera_table.setItem(row, 1, QTableWidgetItem(camera.name))
            self.camera_table.setItem(row, 2, QTableWidgetItem(camera.source))
            self.camera_table.setItem(row, 3, QTableWidgetItem(camera.location))

            status = self.manager.get_camera_status(camera_id)
            self.camera_table.setItem(row, 4, QTableWidgetItem(status))
            self.camera_table.setItem(row, 5, QTableWidgetItem(str(camera.fps)))

    def add_camera(self):
        """Add new camera"""
        dialog = CameraConfigDialog(None, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            config = dialog.get_config()
            self.manager.add_camera(config)
            self.load_cameras()

    def edit_camera(self):
        """Edit selected camera"""
        row = self.camera_table.currentRow()
        if row < 0:
            return

        camera_id = int(self.camera_table.item(row, 0).text())
        camera = self.manager.cameras[camera_id]

        dialog = CameraConfigDialog(camera, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            config = dialog.get_config()
            self.manager.update_camera(camera_id, config)
            self.load_cameras()

    def remove_camera(self):
        """Remove selected camera"""
        row = self.camera_table.currentRow()
        if row < 0:
            return

        camera_id = int(self.camera_table.item(row, 0).text())

        reply = QMessageBox.question(
            self, 'Confirm Delete',
            f'Are you sure you want to delete camera ID {camera_id}?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply == QMessageBox.StandardButton.Yes:
            self.manager.remove_camera(camera_id)
            self.load_cameras()


class CameraConfigDialog(QDialog):
    """Dialog for configuring a camera"""

    def __init__(self, camera: CameraConfig = None, parent=None):
        super().__init__(parent)
        self.camera = camera
        self.setWindowTitle("Camera Configuration")
        self.setMinimumWidth(500)
        self.init_ui()

        if camera:
            self.load_config(camera)

    def init_ui(self):
        """Initialize UI"""
        layout = QVBoxLayout()

        # Form fields
        form_layout = QGridLayout()

        row = 0

        # Name
        form_layout.addWidget(QLabel("Name:"), row, 0)
        self.name_edit = QLineEdit()
        form_layout.addWidget(self.name_edit, row, 1)
        row += 1

        # Source
        form_layout.addWidget(QLabel("Source:"), row, 0)
        source_layout = QHBoxLayout()
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("0, rtsp://..., or file path")
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self.browse_source)
        source_layout.addWidget(self.source_edit)
        source_layout.addWidget(browse_btn)
        form_layout.addLayout(source_layout, row, 1)
        row += 1

        # Location
        form_layout.addWidget(QLabel("Location:"), row, 0)
        self.location_edit = QLineEdit()
        form_layout.addWidget(self.location_edit, row, 1)
        row += 1

        # FPS
        form_layout.addWidget(QLabel("FPS:"), row, 0)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 120)
        self.fps_spin.setValue(30)
        form_layout.addWidget(self.fps_spin, row, 1)
        row += 1

        # Resolution
        form_layout.addWidget(QLabel("Resolution:"), row, 0)
        res_layout = QHBoxLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(320, 3840)
        self.width_spin.setValue(1920)
        res_layout.addWidget(self.width_spin)
        res_layout.addWidget(QLabel("x"))
        self.height_spin = QSpinBox()
        self.height_spin.setRange(240, 2160)
        self.height_spin.setValue(1080)
        res_layout.addWidget(self.height_spin)
        form_layout.addLayout(res_layout, row, 1)
        row += 1

        # Checkboxes
        self.enabled_check = QCheckBox("Enabled")
        self.enabled_check.setChecked(True)
        form_layout.addWidget(self.enabled_check, row, 0, 1, 2)
        row += 1

        self.detection_check = QCheckBox("Detection Enabled")
        self.detection_check.setChecked(True)
        form_layout.addWidget(self.detection_check, row, 0, 1, 2)
        row += 1

        self.recording_check = QCheckBox("Recording Enabled")
        form_layout.addWidget(self.recording_check, row, 0, 1, 2)
        row += 1

        self.analytics_check = QCheckBox("Analytics Enabled")
        self.analytics_check.setChecked(True)
        form_layout.addWidget(self.analytics_check, row, 0, 1, 2)

        layout.addLayout(form_layout)

        # Buttons
        button_layout = QHBoxLayout()
        save_btn = QPushButton("Save")
        cancel_btn = QPushButton("Cancel")

        save_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)

        button_layout.addStretch()
        button_layout.addWidget(save_btn)
        button_layout.addWidget(cancel_btn)

        layout.addLayout(button_layout)

        self.setLayout(layout)

    def browse_source(self):
        """Browse for video file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        if file_path:
            self.source_edit.setText(file_path)

    def load_config(self, camera: CameraConfig):
        """Load camera configuration"""
        self.name_edit.setText(camera.name)
        self.source_edit.setText(camera.source)
        self.location_edit.setText(camera.location)
        self.fps_spin.setValue(camera.fps)
        self.width_spin.setValue(camera.resolution[0])
        self.height_spin.setValue(camera.resolution[1])
        self.enabled_check.setChecked(camera.enabled)
        self.detection_check.setChecked(camera.detection_enabled)
        self.recording_check.setChecked(camera.recording_enabled)
        self.analytics_check.setChecked(camera.analytics_enabled)

    def get_config(self) -> CameraConfig:
        """Get camera configuration"""
        return CameraConfig(
            id=self.camera.id if self.camera else 0,
            name=self.name_edit.text(),
            source=self.source_edit.text(),
            location=self.location_edit.text(),
            enabled=self.enabled_check.isChecked(),
            fps=self.fps_spin.value(),
            resolution=(self.width_spin.value(), self.height_spin.value()),
            detection_enabled=self.detection_check.isChecked(),
            recording_enabled=self.recording_check.isChecked(),
            analytics_enabled=self.analytics_check.isChecked()
        )
