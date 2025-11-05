"""
Advanced Analytics Module
Crowd counting, person re-identification, heat mapping, and predictive analytics
"""

import cv2
import numpy as np
from collections import deque, defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import sqlite3
import json
from dataclasses import dataclass
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel,
    QComboBox, QPushButton, QTableWidget, QTableWidgetItem,
    QGroupBox, QGridLayout, QSlider, QSpinBox
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal


@dataclass
class PersonFeature:
    """Person feature representation for re-identification"""
    person_id: int
    timestamp: datetime
    bbox: Tuple[int, int, int, int]
    feature_vector: np.ndarray
    color_histogram: np.ndarray
    height: float
    camera_id: int
    confidence: float


@dataclass
class CrowdMetrics:
    """Crowd metrics dataclass"""
    count: int
    density: float
    flow_direction: Tuple[float, float]
    speed: float
    congestion_level: str  # 'low', 'medium', 'high', 'critical'
    timestamp: datetime


class PersonReIdentification:
    """Person re-identification across cameras and time"""

    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold
        self.person_database: Dict[int, List[PersonFeature]] = defaultdict(list)
        self.next_person_id = 1
        self.tracking_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=100))

    def extract_features(self, frame: np.ndarray, bbox: Tuple[int, int, int, int],
                        camera_id: int = 0) -> PersonFeature:
        """Extract features from person bounding box"""
        x1, y1, x2, y2 = bbox
        person_crop = frame[int(y1):int(y2), int(x1):int(x2)]

        if person_crop.size == 0:
            return None

        # Color histogram (HSV)
        hsv = cv2.cvtColor(person_crop, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [30], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [32], [0, 256])

        color_histogram = np.concatenate([
            hist_h.flatten(),
            hist_s.flatten(),
            hist_v.flatten()
        ])
        color_histogram = color_histogram / (color_histogram.sum() + 1e-7)

        # Simple feature vector (HOG-like)
        gray = cv2.cvtColor(person_crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 128))

        # Gradient features
        gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1)
        magnitude = np.sqrt(gx**2 + gy**2)

        # Divide into cells and compute histogram
        cell_size = 8
        cells_x = resized.shape[1] // cell_size
        cells_y = resized.shape[0] // cell_size
        features = []

        for i in range(cells_y):
            for j in range(cells_x):
                cell_mag = magnitude[i*cell_size:(i+1)*cell_size,
                                   j*cell_size:(j+1)*cell_size]
                features.append(cell_mag.mean())

        feature_vector = np.array(features)
        feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-7)

        # Height estimation
        height = y2 - y1

        return PersonFeature(
            person_id=0,  # Will be assigned
            timestamp=datetime.now(),
            bbox=bbox,
            feature_vector=feature_vector,
            color_histogram=color_histogram,
            height=height,
            camera_id=camera_id,
            confidence=1.0
        )

    def compute_similarity(self, feat1: PersonFeature, feat2: PersonFeature) -> float:
        """Compute similarity between two person features"""
        # Feature vector similarity (cosine)
        feat_sim = np.dot(feat1.feature_vector, feat2.feature_vector)

        # Color histogram similarity (correlation)
        color_sim = cv2.compareHist(
            feat1.color_histogram.astype(np.float32).reshape(-1, 1),
            feat2.color_histogram.astype(np.float32).reshape(-1, 1),
            cv2.HISTCMP_CORREL
        )

        # Height similarity
        height_diff = abs(feat1.height - feat2.height) / max(feat1.height, feat2.height)
        height_sim = 1.0 - min(height_diff, 1.0)

        # Combined similarity
        similarity = 0.4 * feat_sim + 0.4 * color_sim + 0.2 * height_sim

        return max(0, min(1, similarity))

    def identify_person(self, feature: PersonFeature) -> int:
        """Identify person or assign new ID"""
        best_match_id = -1
        best_similarity = 0

        # Compare with existing persons
        for person_id, features in self.person_database.items():
            if not features:
                continue

            # Compare with recent features
            recent_features = features[-5:]  # Last 5 observations

            for existing_feature in recent_features:
                # Skip if same camera and too close in time
                if (existing_feature.camera_id == feature.camera_id and
                    (feature.timestamp - existing_feature.timestamp).total_seconds() < 0.5):
                    continue

                similarity = self.compute_similarity(feature, existing_feature)

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = person_id

        # Assign ID
        if best_similarity >= self.similarity_threshold:
            feature.person_id = best_match_id
        else:
            feature.person_id = self.next_person_id
            self.next_person_id += 1

        # Add to database
        self.person_database[feature.person_id].append(feature)
        self.tracking_history[feature.person_id].append({
            'timestamp': feature.timestamp,
            'bbox': feature.bbox,
            'camera_id': feature.camera_id
        })

        return feature.person_id

    def get_person_trajectory(self, person_id: int) -> List[Dict]:
        """Get person trajectory across cameras"""
        return list(self.tracking_history[person_id])

    def get_statistics(self) -> Dict:
        """Get re-identification statistics"""
        total_persons = len(self.person_database)
        total_detections = sum(len(features) for features in self.person_database.values())

        cross_camera_tracks = sum(
            1 for features in self.person_database.values()
            if len(set(f.camera_id for f in features)) > 1
        )

        return {
            'total_persons': total_persons,
            'total_detections': total_detections,
            'cross_camera_tracks': cross_camera_tracks,
            'avg_detections_per_person': total_detections / max(total_persons, 1)
        }


class CrowdAnalyzer:
    """Advanced crowd analysis"""

    def __init__(self, frame_width: int = 1920, frame_height: int = 1080):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.heatmap = np.zeros((frame_height, frame_width), dtype=np.float32)
        self.position_history: deque = deque(maxlen=100)
        self.crowd_history: deque = deque(maxlen=100)

    def analyze_crowd(self, detections: List[Tuple[int, int, int, int]]) -> CrowdMetrics:
        """Analyze crowd from detections"""
        count = len(detections)

        if count == 0:
            return CrowdMetrics(
                count=0,
                density=0,
                flow_direction=(0, 0),
                speed=0,
                congestion_level='low',
                timestamp=datetime.now()
            )

        # Calculate density
        occupied_area = sum([(x2-x1) * (y2-y1) for x1, y1, x2, y2 in detections])
        total_area = self.frame_width * self.frame_height
        density = occupied_area / total_area

        # Calculate centroids
        centroids = np.array([
            [(x1 + x2) / 2, (y1 + y2) / 2]
            for x1, y1, x2, y2 in detections
        ])

        # Store position history
        self.position_history.append({
            'timestamp': datetime.now(),
            'centroids': centroids
        })

        # Calculate flow direction and speed
        flow_direction = (0, 0)
        speed = 0

        if len(self.position_history) >= 2:
            prev_positions = self.position_history[-2]['centroids']
            curr_positions = centroids

            # Match closest points
            if len(prev_positions) > 0 and len(curr_positions) > 0:
                movements = []

                for curr_point in curr_positions:
                    distances = np.linalg.norm(prev_positions - curr_point, axis=1)
                    if len(distances) > 0:
                        closest_idx = np.argmin(distances)
                        if distances[closest_idx] < 100:  # Max movement threshold
                            movement = curr_point - prev_positions[closest_idx]
                            movements.append(movement)

                if movements:
                    avg_movement = np.mean(movements, axis=0)
                    flow_direction = tuple(avg_movement)
                    speed = np.linalg.norm(avg_movement)

        # Determine congestion level
        if density < 0.1 or count < 5:
            congestion_level = 'low'
        elif density < 0.2 or count < 15:
            congestion_level = 'medium'
        elif density < 0.35 or count < 30:
            congestion_level = 'high'
        else:
            congestion_level = 'critical'

        metrics = CrowdMetrics(
            count=count,
            density=density,
            flow_direction=flow_direction,
            speed=speed,
            congestion_level=congestion_level,
            timestamp=datetime.now()
        )

        self.crowd_history.append(metrics)

        return metrics

    def update_heatmap(self, detections: List[Tuple[int, int, int, int]], decay: float = 0.95):
        """Update heatmap with detections"""
        # Decay existing heatmap
        self.heatmap *= decay

        # Add new detections
        for x1, y1, x2, y2 in detections:
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # Add gaussian blob
            y_min = max(0, cy - 30)
            y_max = min(self.frame_height, cy + 30)
            x_min = max(0, cx - 30)
            x_max = min(self.frame_width, cx + 30)

            if y_max > y_min and x_max > x_min:
                self.heatmap[y_min:y_max, x_min:x_max] += 1.0

    def get_heatmap_image(self, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """Get heatmap as colored image"""
        # Normalize heatmap
        normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_uint8 = normalized.astype(np.uint8)

        # Apply gaussian blur
        blurred = cv2.GaussianBlur(heatmap_uint8, (25, 25), 0)

        # Apply colormap
        colored = cv2.applyColorMap(blurred, colormap)

        return colored

    def get_hotspots(self, threshold: float = 0.7, min_area: int = 100) -> List[Dict]:
        """Detect hotspots in heatmap"""
        # Threshold heatmap
        normalized = self.heatmap / (self.heatmap.max() + 1e-7)
        thresholded = (normalized > threshold).astype(np.uint8) * 255

        # Find contours
        contours, _ = cv2.findContours(
            thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        hotspots = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + w//2, y + h//2

                hotspots.append({
                    'center': (cx, cy),
                    'bbox': (x, y, x+w, y+h),
                    'area': area,
                    'intensity': normalized[cy, cx]
                })

        return hotspots


class PredictiveAnalytics:
    """Predictive analytics for incident forecasting"""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or "incidents.db"
        self.incident_history: deque = deque(maxlen=1000)

    def load_historical_data(self, days: int = 30):
        """Load historical incident data"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cutoff_date = datetime.now() - timedelta(days=days)

            cursor.execute('''
                SELECT type, timestamp, confidence, details
                FROM incidents
                WHERE timestamp >= ?
                ORDER BY timestamp
            ''', (cutoff_date.isoformat(),))

            rows = cursor.fetchall()
            conn.close()

            self.incident_history.clear()
            for row in rows:
                self.incident_history.append({
                    'type': row[0],
                    'timestamp': datetime.fromisoformat(row[1]),
                    'confidence': row[2],
                    'details': json.loads(row[3]) if row[3] else {}
                })

            return len(self.incident_history)

        except Exception as e:
            print(f"Error loading historical data: {e}")
            return 0

    def predict_incident_probability(self, incident_type: str, time_window: int = 60) -> Dict:
        """Predict probability of incident type in next time window (minutes)"""
        if not self.incident_history:
            return {'probability': 0, 'confidence': 0, 'expected_time': None}

        # Filter incidents of this type
        type_incidents = [
            inc for inc in self.incident_history
            if inc['type'] == incident_type
        ]

        if not type_incidents:
            return {'probability': 0, 'confidence': 0, 'expected_time': None}

        # Calculate time intervals between incidents
        intervals = []
        for i in range(1, len(type_incidents)):
            delta = (type_incidents[i]['timestamp'] - type_incidents[i-1]['timestamp'])
            intervals.append(delta.total_seconds() / 60)  # Convert to minutes

        if not intervals:
            return {'probability': 0, 'confidence': 0, 'expected_time': None}

        # Calculate statistics
        avg_interval = np.mean(intervals)
        std_interval = np.std(intervals)

        # Time since last incident
        last_incident_time = type_incidents[-1]['timestamp']
        time_since_last = (datetime.now() - last_incident_time).total_seconds() / 60

        # Probability estimation (exponential distribution)
        lambda_param = 1.0 / avg_interval if avg_interval > 0 else 0
        probability = 1 - np.exp(-lambda_param * time_window)

        # Confidence based on data size and variance
        confidence = min(1.0, len(intervals) / 100) * (1.0 - min(1.0, std_interval / avg_interval))

        # Expected time
        if time_since_last < avg_interval:
            expected_time = avg_interval - time_since_last
        else:
            expected_time = avg_interval * 0.5  # Overdue, expect soon

        return {
            'probability': probability,
            'confidence': confidence,
            'expected_time_minutes': expected_time,
            'avg_interval_minutes': avg_interval,
            'time_since_last_minutes': time_since_last
        }

    def get_risk_score(self, current_crowd_count: int = 0,
                      current_congestion: str = 'low') -> Dict:
        """Calculate overall risk score"""
        # Base risk from recent incidents
        recent_incidents = [
            inc for inc in self.incident_history
            if (datetime.now() - inc['timestamp']).total_seconds() < 3600  # Last hour
        ]

        incident_risk = min(1.0, len(recent_incidents) / 10)

        # Crowd risk
        crowd_risk_map = {'low': 0.1, 'medium': 0.3, 'high': 0.6, 'critical': 0.9}
        crowd_risk = crowd_risk_map.get(current_congestion, 0)

        # Combined risk score
        risk_score = 0.6 * incident_risk + 0.4 * crowd_risk

        # Risk level
        if risk_score < 0.3:
            risk_level = 'Low'
        elif risk_score < 0.6:
            risk_level = 'Medium'
        elif risk_score < 0.8:
            risk_level = 'High'
        else:
            risk_level = 'Critical'

        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'incident_risk': incident_risk,
            'crowd_risk': crowd_risk,
            'recent_incidents_count': len(recent_incidents)
        }


class AdvancedAnalyticsDashboard(QWidget):
    """Advanced analytics dashboard widget"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.person_reid = PersonReIdentification()
        self.crowd_analyzer = CrowdAnalyzer()
        self.predictive = PredictiveAnalytics()
        self.init_ui()

        # Update timer
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_dashboard)
        self.update_timer.start(1000)  # Update every second

    def init_ui(self):
        """Initialize UI"""
        layout = QVBoxLayout()

        # Tabs
        tabs = QTabWidget()

        # Crowd Analytics Tab
        crowd_tab = self.create_crowd_tab()
        tabs.addTab(crowd_tab, "Crowd Analytics")

        # Person Re-ID Tab
        reid_tab = self.create_reid_tab()
        tabs.addTab(reid_tab, "Person Re-Identification")

        # Predictive Analytics Tab
        predictive_tab = self.create_predictive_tab()
        tabs.addTab(predictive_tab, "Predictive Analytics")

        # Heatmap Tab
        heatmap_tab = self.create_heatmap_tab()
        tabs.addTab(heatmap_tab, "Heat Maps")

        layout.addWidget(tabs)

        self.setLayout(layout)

    def create_crowd_tab(self) -> QWidget:
        """Create crowd analytics tab"""
        widget = QWidget()
        layout = QVBoxLayout()

        # Metrics display
        metrics_group = QGroupBox("Current Metrics")
        metrics_layout = QGridLayout()

        self.crowd_count_label = QLabel("0")
        self.crowd_density_label = QLabel("0%")
        self.congestion_label = QLabel("Low")
        self.flow_speed_label = QLabel("0")

        metrics_layout.addWidget(QLabel("Count:"), 0, 0)
        metrics_layout.addWidget(self.crowd_count_label, 0, 1)
        metrics_layout.addWidget(QLabel("Density:"), 1, 0)
        metrics_layout.addWidget(self.crowd_density_label, 1, 1)
        metrics_layout.addWidget(QLabel("Congestion:"), 2, 0)
        metrics_layout.addWidget(self.congestion_label, 2, 1)
        metrics_layout.addWidget(QLabel("Flow Speed:"), 3, 0)
        metrics_layout.addWidget(self.flow_speed_label, 3, 1)

        metrics_group.setLayout(metrics_layout)
        layout.addWidget(metrics_group)

        # Chart
        self.crowd_figure = Figure(figsize=(8, 4))
        self.crowd_canvas = FigureCanvasQTAgg(self.crowd_figure)
        layout.addWidget(self.crowd_canvas)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_reid_tab(self) -> QWidget:
        """Create person re-identification tab"""
        widget = QWidget()
        layout = QVBoxLayout()

        # Statistics
        stats_group = QGroupBox("Re-Identification Statistics")
        stats_layout = QGridLayout()

        self.total_persons_label = QLabel("0")
        self.cross_camera_label = QLabel("0")
        self.avg_detections_label = QLabel("0")

        stats_layout.addWidget(QLabel("Total Persons:"), 0, 0)
        stats_layout.addWidget(self.total_persons_label, 0, 1)
        stats_layout.addWidget(QLabel("Cross-Camera Tracks:"), 1, 0)
        stats_layout.addWidget(self.cross_camera_label, 1, 1)
        stats_layout.addWidget(QLabel("Avg Detections/Person:"), 2, 0)
        stats_layout.addWidget(self.avg_detections_label, 2, 1)

        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)

        # Person table
        self.reid_table = QTableWidget()
        self.reid_table.setColumnCount(5)
        self.reid_table.setHorizontalHeaderLabels([
            'Person ID', 'First Seen', 'Last Seen', 'Cameras', 'Detections'
        ])
        layout.addWidget(self.reid_table)

        widget.setLayout(layout)
        return widget

    def create_predictive_tab(self) -> QWidget:
        """Create predictive analytics tab"""
        widget = QWidget()
        layout = QVBoxLayout()

        # Risk score
        risk_group = QGroupBox("Current Risk Assessment")
        risk_layout = QVBoxLayout()

        self.risk_score_label = QLabel("Risk Score: 0.00")
        self.risk_score_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        self.risk_level_label = QLabel("Risk Level: Low")
        self.risk_level_label.setStyleSheet("font-size: 16px;")

        risk_layout.addWidget(self.risk_score_label)
        risk_layout.addWidget(self.risk_level_label)

        risk_group.setLayout(risk_layout)
        layout.addWidget(risk_group)

        # Predictions table
        pred_group = QGroupBox("Incident Predictions (Next 60 min)")
        pred_layout = QVBoxLayout()

        self.predictions_table = QTableWidget()
        self.predictions_table.setColumnCount(4)
        self.predictions_table.setHorizontalHeaderLabels([
            'Incident Type', 'Probability', 'Confidence', 'Expected Time (min)'
        ])

        pred_layout.addWidget(self.predictions_table)
        pred_group.setLayout(pred_layout)
        layout.addWidget(pred_group)

        # Load data button
        load_btn = QPushButton("Load Historical Data (30 days)")
        load_btn.clicked.connect(self.load_historical_data)
        layout.addWidget(load_btn)

        widget.setLayout(layout)
        return widget

    def create_heatmap_tab(self) -> QWidget:
        """Create heatmap tab"""
        widget = QWidget()
        layout = QVBoxLayout()

        # Controls
        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel("Decay Rate:"))

        self.decay_slider = QSlider(Qt.Orientation.Horizontal)
        self.decay_slider.setRange(85, 99)
        self.decay_slider.setValue(95)
        control_layout.addWidget(self.decay_slider)

        self.decay_value_label = QLabel("0.95")
        control_layout.addWidget(self.decay_value_label)

        self.decay_slider.valueChanged.connect(
            lambda v: self.decay_value_label.setText(f"{v/100:.2f}")
        )

        control_layout.addStretch()
        layout.addLayout(control_layout)

        # Heatmap display
        self.heatmap_label = QLabel()
        self.heatmap_label.setMinimumSize(640, 480)
        self.heatmap_label.setStyleSheet("background-color: black; border: 2px solid gray;")
        self.heatmap_label.setScaledContents(True)
        layout.addWidget(self.heatmap_label)

        # Hotspots table
        hotspot_group = QGroupBox("Detected Hotspots")
        hotspot_layout = QVBoxLayout()

        self.hotspots_table = QTableWidget()
        self.hotspots_table.setColumnCount(4)
        self.hotspots_table.setHorizontalHeaderLabels([
            'Center', 'Area', 'Intensity', 'Status'
        ])

        hotspot_layout.addWidget(self.hotspots_table)
        hotspot_group.setLayout(hotspot_layout)
        layout.addWidget(hotspot_group)

        widget.setLayout(layout)
        return widget

    def update_dashboard(self):
        """Update dashboard displays"""
        # This will be called by main application with latest data
        pass

    def update_crowd_metrics(self, metrics: CrowdMetrics):
        """Update crowd metrics display"""
        self.crowd_count_label.setText(str(metrics.count))
        self.crowd_density_label.setText(f"{metrics.density*100:.1f}%")
        self.congestion_label.setText(metrics.congestion_level.title())
        self.flow_speed_label.setText(f"{metrics.speed:.2f}")

        # Update congestion label color
        color_map = {
            'low': 'green',
            'medium': 'orange',
            'high': 'red',
            'critical': 'darkred'
        }
        color = color_map.get(metrics.congestion_level, 'black')
        self.congestion_label.setStyleSheet(f"color: {color}; font-weight: bold;")

    def update_reid_stats(self, stats: Dict):
        """Update re-identification statistics"""
        self.total_persons_label.setText(str(stats['total_persons']))
        self.cross_camera_label.setText(str(stats['cross_camera_tracks']))
        self.avg_detections_label.setText(f"{stats['avg_detections_per_person']:.2f}")

    def load_historical_data(self):
        """Load historical data for predictions"""
        count = self.predictive.load_historical_data(days=30)
        QMessageBox.information(
            self, "Data Loaded",
            f"Loaded {count} historical incidents for analysis."
        )
