"""
Performance Monitoring System
Real-time system metrics, GPU monitoring, and performance analytics
"""

import psutil
import time
import threading
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Deque
from dataclasses import dataclass
import json
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SystemMetrics:
    """System metrics snapshot"""
    timestamp: datetime
    cpu_percent: float
    cpu_per_core: List[float]
    memory_percent: float
    memory_used_gb: float
    memory_available_gb: float
    disk_usage_percent: float
    disk_read_mb: float
    disk_write_mb: float
    network_sent_mb: float
    network_recv_mb: float
    gpu_utilization: Optional[float] = None
    gpu_memory_used_gb: Optional[float] = None
    gpu_memory_total_gb: Optional[float] = None
    gpu_temperature: Optional[float] = None
    process_count: int = 0
    thread_count: int = 0


@dataclass
class PerformanceStats:
    """Performance statistics"""
    avg_fps: float
    min_fps: float
    max_fps: float
    avg_inference_time_ms: float
    avg_frame_processing_ms: float
    total_frames_processed: int
    total_detections: int
    avg_detections_per_frame: float
    uptime_seconds: float


class PerformanceMonitor:
    """Real-time performance monitoring"""

    def __init__(self, history_size: int = 3600):  # 1 hour of seconds
        self.history_size = history_size
        self.metrics_history: Deque[SystemMetrics] = deque(maxlen=history_size)
        self.fps_history: Deque[float] = deque(maxlen=100)
        self.inference_time_history: Deque[float] = deque(maxlen=100)
        self.frame_processing_history: Deque[float] = deque(maxlen=100)

        self.monitoring = False
        self.monitor_thread = None
        self.monitor_interval = 1.0  # seconds

        self.start_time = datetime.now()
        self.total_frames = 0
        self.total_detections = 0

        # Initial network/disk counters
        self.last_disk_io = psutil.disk_io_counters()
        self.last_net_io = psutil.net_io_counters()
        self.last_check_time = time.time()

        # GPU support
        self.gpu_available = False
        self._init_gpu_monitoring()

    def _init_gpu_monitoring(self):
        """Initialize GPU monitoring"""
        try:
            import torch
            if torch.cuda.is_available():
                self.gpu_available = True
                logger.info("GPU monitoring enabled")
        except ImportError:
            pass

        # Try pynvml for more detailed GPU stats
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml_available = True
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            logger.info("NVML GPU monitoring initialized")
        except:
            self.nvml_available = False

    def start_monitoring(self):
        """Start background monitoring"""
        if self.monitoring:
            return

        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("Performance monitoring started")

    def stop_monitoring(self):
        """Stop background monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        logger.info("Performance monitoring stopped")

    def _monitor_loop(self):
        """Background monitoring loop"""
        while self.monitoring:
            try:
                metrics = self.collect_metrics()
                self.metrics_history.append(metrics)
                time.sleep(self.monitor_interval)
            except Exception as e:
                logger.error(f"Monitoring error: {e}")

    def collect_metrics(self) -> SystemMetrics:
        """Collect current system metrics"""
        current_time = time.time()
        time_delta = current_time - self.last_check_time

        # CPU
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_per_core = psutil.cpu_percent(interval=0.1, percpu=True)

        # Memory
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        memory_used_gb = memory.used / (1024 ** 3)
        memory_available_gb = memory.available / (1024 ** 3)

        # Disk
        disk = psutil.disk_usage('/')
        disk_usage_percent = disk.percent

        # Disk I/O
        current_disk_io = psutil.disk_io_counters()
        disk_read_mb = (current_disk_io.read_bytes - self.last_disk_io.read_bytes) / (1024 ** 2) / time_delta
        disk_write_mb = (current_disk_io.write_bytes - self.last_disk_io.write_bytes) / (1024 ** 2) / time_delta
        self.last_disk_io = current_disk_io

        # Network I/O
        current_net_io = psutil.net_io_counters()
        network_sent_mb = (current_net_io.bytes_sent - self.last_net_io.bytes_sent) / (1024 ** 2) / time_delta
        network_recv_mb = (current_net_io.bytes_recv - self.last_net_io.bytes_recv) / (1024 ** 2) / time_delta
        self.last_net_io = current_net_io

        self.last_check_time = current_time

        # Process info
        process_count = len(psutil.pids())
        thread_count = sum(p.num_threads() for p in psutil.process_iter(['num_threads']))

        # GPU metrics
        gpu_utilization = None
        gpu_memory_used_gb = None
        gpu_memory_total_gb = None
        gpu_temperature = None

        if self.gpu_available:
            gpu_utilization, gpu_memory_used_gb, gpu_memory_total_gb, gpu_temperature = self._get_gpu_metrics()

        return SystemMetrics(
            timestamp=datetime.now(),
            cpu_percent=cpu_percent,
            cpu_per_core=cpu_per_core,
            memory_percent=memory_percent,
            memory_used_gb=memory_used_gb,
            memory_available_gb=memory_available_gb,
            disk_usage_percent=disk_usage_percent,
            disk_read_mb=disk_read_mb,
            disk_write_mb=disk_write_mb,
            network_sent_mb=network_sent_mb,
            network_recv_mb=network_recv_mb,
            gpu_utilization=gpu_utilization,
            gpu_memory_used_gb=gpu_memory_used_gb,
            gpu_memory_total_gb=gpu_memory_total_gb,
            gpu_temperature=gpu_temperature,
            process_count=process_count,
            thread_count=thread_count
        )

    def _get_gpu_metrics(self) -> tuple:
        """Get GPU metrics"""
        try:
            if hasattr(self, 'nvml_available') and self.nvml_available:
                import pynvml

                # Utilization
                util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
                gpu_utilization = util.gpu

                # Memory
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                gpu_memory_used_gb = mem_info.used / (1024 ** 3)
                gpu_memory_total_gb = mem_info.total / (1024 ** 3)

                # Temperature
                gpu_temperature = pynvml.nvmlDeviceGetTemperature(
                    self.gpu_handle,
                    pynvml.NVML_TEMPERATURE_GPU
                )

                return gpu_utilization, gpu_memory_used_gb, gpu_memory_total_gb, gpu_temperature

            else:
                # Fallback to torch
                import torch
                if torch.cuda.is_available():
                    gpu_memory_used_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
                    gpu_memory_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                    return None, gpu_memory_used_gb, gpu_memory_total_gb, None

        except Exception as e:
            logger.error(f"GPU metrics error: {e}")

        return None, None, None, None

    def record_frame_processing(self, fps: float, inference_time_ms: float,
                               total_time_ms: float, num_detections: int):
        """Record frame processing metrics"""
        self.fps_history.append(fps)
        self.inference_time_history.append(inference_time_ms)
        self.frame_processing_history.append(total_time_ms)
        self.total_frames += 1
        self.total_detections += num_detections

    def get_performance_stats(self) -> PerformanceStats:
        """Get current performance statistics"""
        uptime = (datetime.now() - self.start_time).total_seconds()

        avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0
        min_fps = min(self.fps_history) if self.fps_history else 0
        max_fps = max(self.fps_history) if self.fps_history else 0

        avg_inference = sum(self.inference_time_history) / len(self.inference_time_history) if self.inference_time_history else 0
        avg_processing = sum(self.frame_processing_history) / len(self.frame_processing_history) if self.frame_processing_history else 0

        avg_detections = self.total_detections / max(self.total_frames, 1)

        return PerformanceStats(
            avg_fps=avg_fps,
            min_fps=min_fps,
            max_fps=max_fps,
            avg_inference_time_ms=avg_inference,
            avg_frame_processing_ms=avg_processing,
            total_frames_processed=self.total_frames,
            total_detections=self.total_detections,
            avg_detections_per_frame=avg_detections,
            uptime_seconds=uptime
        )

    def get_metrics_summary(self, last_n_seconds: int = 60) -> Dict:
        """Get summary of metrics for last N seconds"""
        cutoff_time = datetime.now() - timedelta(seconds=last_n_seconds)
        recent_metrics = [m for m in self.metrics_history if m.timestamp >= cutoff_time]

        if not recent_metrics:
            return {}

        return {
            'avg_cpu_percent': sum(m.cpu_percent for m in recent_metrics) / len(recent_metrics),
            'max_cpu_percent': max(m.cpu_percent for m in recent_metrics),
            'avg_memory_percent': sum(m.memory_percent for m in recent_metrics) / len(recent_metrics),
            'max_memory_percent': max(m.memory_percent for m in recent_metrics),
            'avg_gpu_utilization': sum(m.gpu_utilization for m in recent_metrics if m.gpu_utilization) /
                                  len([m for m in recent_metrics if m.gpu_utilization]) if any(m.gpu_utilization for m in recent_metrics) else None,
            'avg_gpu_memory_used': sum(m.gpu_memory_used_gb for m in recent_metrics if m.gpu_memory_used_gb) /
                                  len([m for m in recent_metrics if m.gpu_memory_used_gb]) if any(m.gpu_memory_used_gb for m in recent_metrics) else None,
            'avg_disk_read_mb_s': sum(m.disk_read_mb for m in recent_metrics) / len(recent_metrics),
            'avg_disk_write_mb_s': sum(m.disk_write_mb for m in recent_metrics) / len(recent_metrics),
            'avg_network_sent_mb_s': sum(m.network_sent_mb for m in recent_metrics) / len(recent_metrics),
            'avg_network_recv_mb_s': sum(m.network_recv_mb for m in recent_metrics) / len(recent_metrics),
            'sample_count': len(recent_metrics)
        }

    def get_system_health_score(self) -> Dict:
        """Calculate overall system health score"""
        current = self.collect_metrics()

        # Score components (0-100)
        cpu_score = max(0, 100 - current.cpu_percent)
        memory_score = max(0, 100 - current.memory_percent)
        disk_score = max(0, 100 - current.disk_usage_percent)

        # GPU score if available
        gpu_score = 100
        if current.gpu_utilization is not None:
            gpu_score = max(0, 100 - current.gpu_utilization)

        # Overall score (weighted average)
        overall_score = (
            cpu_score * 0.3 +
            memory_score * 0.3 +
            disk_score * 0.2 +
            gpu_score * 0.2
        )

        # Health status
        if overall_score >= 80:
            status = "Excellent"
        elif overall_score >= 60:
            status = "Good"
        elif overall_score >= 40:
            status = "Fair"
        elif overall_score >= 20:
            status = "Poor"
        else:
            status = "Critical"

        return {
            'overall_score': overall_score,
            'status': status,
            'cpu_score': cpu_score,
            'memory_score': memory_score,
            'disk_score': disk_score,
            'gpu_score': gpu_score,
            'timestamp': current.timestamp.isoformat()
        }

    def export_metrics(self, filepath: str, format: str = 'json'):
        """Export metrics history to file"""
        if format == 'json':
            data = []
            for metric in self.metrics_history:
                data.append({
                    'timestamp': metric.timestamp.isoformat(),
                    'cpu_percent': metric.cpu_percent,
                    'memory_percent': metric.memory_percent,
                    'gpu_utilization': metric.gpu_utilization,
                    'disk_usage': metric.disk_usage_percent,
                    'network_sent_mb': metric.network_sent_mb,
                    'network_recv_mb': metric.network_recv_mb
                })

            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)

        elif format == 'csv':
            import csv
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Timestamp', 'CPU %', 'Memory %', 'GPU %', 'Disk %',
                    'Network Sent MB/s', 'Network Recv MB/s'
                ])

                for metric in self.metrics_history:
                    writer.writerow([
                        metric.timestamp.isoformat(),
                        metric.cpu_percent,
                        metric.memory_percent,
                        metric.gpu_utilization or '',
                        metric.disk_usage_percent,
                        metric.network_sent_mb,
                        metric.network_recv_mb
                    ])

        logger.info(f"Exported metrics to {filepath}")

    def get_alerts(self) -> List[Dict]:
        """Get performance alerts"""
        alerts = []
        current = self.collect_metrics()

        # CPU alerts
        if current.cpu_percent > 90:
            alerts.append({
                'type': 'critical',
                'component': 'CPU',
                'message': f'CPU usage critically high: {current.cpu_percent:.1f}%',
                'value': current.cpu_percent
            })
        elif current.cpu_percent > 75:
            alerts.append({
                'type': 'warning',
                'component': 'CPU',
                'message': f'CPU usage high: {current.cpu_percent:.1f}%',
                'value': current.cpu_percent
            })

        # Memory alerts
        if current.memory_percent > 90:
            alerts.append({
                'type': 'critical',
                'component': 'Memory',
                'message': f'Memory usage critically high: {current.memory_percent:.1f}%',
                'value': current.memory_percent
            })
        elif current.memory_percent > 80:
            alerts.append({
                'type': 'warning',
                'component': 'Memory',
                'message': f'Memory usage high: {current.memory_percent:.1f}%',
                'value': current.memory_percent
            })

        # Disk alerts
        if current.disk_usage_percent > 95:
            alerts.append({
                'type': 'critical',
                'component': 'Disk',
                'message': f'Disk space critically low: {current.disk_usage_percent:.1f}% used',
                'value': current.disk_usage_percent
            })
        elif current.disk_usage_percent > 85:
            alerts.append({
                'type': 'warning',
                'component': 'Disk',
                'message': f'Disk space low: {current.disk_usage_percent:.1f}% used',
                'value': current.disk_usage_percent
            })

        # GPU alerts
        if current.gpu_temperature and current.gpu_temperature > 85:
            alerts.append({
                'type': 'critical',
                'component': 'GPU',
                'message': f'GPU temperature critically high: {current.gpu_temperature}°C',
                'value': current.gpu_temperature
            })
        elif current.gpu_temperature and current.gpu_temperature > 75:
            alerts.append({
                'type': 'warning',
                'component': 'GPU',
                'message': f'GPU temperature high: {current.gpu_temperature}°C',
                'value': current.gpu_temperature
            })

        return alerts
