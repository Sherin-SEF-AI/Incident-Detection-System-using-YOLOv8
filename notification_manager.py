"""
Enhanced Notification Manager
Support for Telegram, Discord, Email, SMS, Push notifications, and Webhooks
"""

import requests
import json
import smtplib
import asyncio
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from collections import defaultdict
import sqlite3
from pathlib import Path
import logging
from abc import ABC, abstractmethod
import base64


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class NotificationConfig:
    """Notification configuration"""
    enabled: bool = True
    channels: List[str] = None  # telegram, discord, email, sms, webhook, push
    min_confidence: float = 0.5
    incident_types: List[str] = None  # None means all types
    cooldown_seconds: int = 300  # 5 minutes
    rate_limit_per_hour: int = 60
    include_image: bool = True
    priority: str = "normal"  # low, normal, high, critical


@dataclass
class Notification:
    """Notification data"""
    id: int
    incident_id: int
    incident_type: str
    message: str
    confidence: float
    timestamp: datetime
    channels: List[str]
    status: str  # pending, sent, failed
    image_path: Optional[str] = None
    metadata: Optional[Dict] = None


class NotificationChannel(ABC):
    """Abstract base class for notification channels"""

    def __init__(self, config: Dict):
        self.config = config
        self.enabled = config.get('enabled', True)

    @abstractmethod
    async def send(self, notification: Notification) -> bool:
        """Send notification"""
        pass

    @abstractmethod
    def validate_config(self) -> bool:
        """Validate channel configuration"""
        pass


class TelegramChannel(NotificationChannel):
    """Telegram notification channel"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.bot_token = config.get('bot_token')
        self.chat_id = config.get('chat_id')
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}"

    def validate_config(self) -> bool:
        """Validate Telegram configuration"""
        return bool(self.bot_token and self.chat_id)

    async def send(self, notification: Notification) -> bool:
        """Send Telegram notification"""
        if not self.validate_config():
            logger.error("Telegram: Invalid configuration")
            return False

        try:
            # Prepare message
            message = self._format_message(notification)

            # Send with or without image
            if notification.image_path and Path(notification.image_path).exists():
                return await self._send_with_photo(message, notification.image_path)
            else:
                return await self._send_text(message)

        except Exception as e:
            logger.error(f"Telegram error: {e}")
            return False

    def _format_message(self, notification: Notification) -> str:
        """Format message for Telegram"""
        emoji_map = {
            'fall': '🚨',
            'attack': '⚠️',
            'intrusion': '🚷',
            'loitering': '⏱️',
            'accident': '💥',
            'abandoned_object': '📦'
        }

        emoji = emoji_map.get(notification.incident_type.lower(), '🔔')

        message = f"{emoji} *Incident Detected*\n\n"
        message += f"*Type:* {notification.incident_type}\n"
        message += f"*Confidence:* {notification.confidence:.2%}\n"
        message += f"*Time:* {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n"

        if notification.metadata:
            location = notification.metadata.get('location', 'Unknown')
            camera = notification.metadata.get('camera', 'Unknown')
            message += f"*Location:* {location}\n"
            message += f"*Camera:* {camera}\n"

        message += f"\n{notification.message}"

        return message

    async def _send_text(self, message: str) -> bool:
        """Send text message"""
        url = f"{self.api_url}/sendMessage"
        payload = {
            'chat_id': self.chat_id,
            'text': message,
            'parse_mode': 'Markdown'
        }

        response = requests.post(url, json=payload, timeout=10)
        return response.status_code == 200

    async def _send_with_photo(self, caption: str, image_path: str) -> bool:
        """Send message with photo"""
        url = f"{self.api_url}/sendPhoto"

        with open(image_path, 'rb') as photo:
            files = {'photo': photo}
            data = {
                'chat_id': self.chat_id,
                'caption': caption,
                'parse_mode': 'Markdown'
            }

            response = requests.post(url, files=files, data=data, timeout=10)
            return response.status_code == 200


class DiscordChannel(NotificationChannel):
    """Discord notification channel"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.webhook_url = config.get('webhook_url')

    def validate_config(self) -> bool:
        """Validate Discord configuration"""
        return bool(self.webhook_url)

    async def send(self, notification: Notification) -> bool:
        """Send Discord notification"""
        if not self.validate_config():
            logger.error("Discord: Invalid configuration")
            return False

        try:
            # Prepare embed
            embed = self._create_embed(notification)

            payload = {
                'embeds': [embed],
                'username': 'Incident Detection System'
            }

            # Send with image if available
            if notification.image_path and Path(notification.image_path).exists():
                with open(notification.image_path, 'rb') as f:
                    files = {'file': (Path(notification.image_path).name, f)}
                    response = requests.post(
                        self.webhook_url,
                        data={'payload_json': json.dumps(payload)},
                        files=files,
                        timeout=10
                    )
            else:
                response = requests.post(
                    self.webhook_url,
                    json=payload,
                    timeout=10
                )

            return response.status_code in [200, 204]

        except Exception as e:
            logger.error(f"Discord error: {e}")
            return False

    def _create_embed(self, notification: Notification) -> Dict:
        """Create Discord embed"""
        color_map = {
            'low': 0x2ecc71,      # Green
            'normal': 0x3498db,   # Blue
            'high': 0xe67e22,     # Orange
            'critical': 0xe74c3c  # Red
        }

        priority = notification.metadata.get('priority', 'normal') if notification.metadata else 'normal'
        color = color_map.get(priority, 0x3498db)

        embed = {
            'title': f'🚨 {notification.incident_type} Detected',
            'description': notification.message,
            'color': color,
            'fields': [
                {
                    'name': 'Confidence',
                    'value': f'{notification.confidence:.2%}',
                    'inline': True
                },
                {
                    'name': 'Time',
                    'value': notification.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    'inline': True
                }
            ],
            'timestamp': notification.timestamp.isoformat(),
            'footer': {
                'text': 'Incident Detection System'
            }
        }

        if notification.metadata:
            if 'location' in notification.metadata:
                embed['fields'].append({
                    'name': 'Location',
                    'value': notification.metadata['location'],
                    'inline': True
                })

            if 'camera' in notification.metadata:
                embed['fields'].append({
                    'name': 'Camera',
                    'value': notification.metadata['camera'],
                    'inline': True
                })

        return embed


class EmailChannel(NotificationChannel):
    """Email notification channel"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.smtp_server = config.get('smtp_server', 'smtp.gmail.com')
        self.smtp_port = config.get('smtp_port', 587)
        self.sender_email = config.get('sender_email')
        self.sender_password = config.get('sender_password')
        self.recipient_emails = config.get('recipient_emails', [])

    def validate_config(self) -> bool:
        """Validate email configuration"""
        return bool(
            self.smtp_server and
            self.sender_email and
            self.sender_password and
            self.recipient_emails
        )

    async def send(self, notification: Notification) -> bool:
        """Send email notification"""
        if not self.validate_config():
            logger.error("Email: Invalid configuration")
            return False

        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.sender_email
            msg['To'] = ', '.join(self.recipient_emails)
            msg['Subject'] = f'Incident Alert: {notification.incident_type}'

            # HTML body
            html_body = self._create_html_body(notification)
            msg.attach(MIMEText(html_body, 'html'))

            # Attach image if available
            if notification.image_path and Path(notification.image_path).exists():
                with open(notification.image_path, 'rb') as f:
                    img = MIMEImage(f.read())
                    img.add_header('Content-ID', '<incident_image>')
                    msg.attach(img)

            # Send email
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)

            return True

        except Exception as e:
            logger.error(f"Email error: {e}")
            return False

    def _create_html_body(self, notification: Notification) -> str:
        """Create HTML email body"""
        html = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background-color: #e74c3c; color: white; padding: 20px; text-align: center; }}
                .content {{ background-color: #f9f9f9; padding: 20px; }}
                .footer {{ background-color: #34495e; color: white; padding: 10px; text-align: center; }}
                .detail {{ margin: 10px 0; }}
                .label {{ font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🚨 Incident Alert</h1>
                </div>
                <div class="content">
                    <div class="detail">
                        <span class="label">Type:</span> {notification.incident_type}
                    </div>
                    <div class="detail">
                        <span class="label">Confidence:</span> {notification.confidence:.2%}
                    </div>
                    <div class="detail">
                        <span class="label">Time:</span> {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
        """

        if notification.metadata:
            if 'location' in notification.metadata:
                html += f"""
                    <div class="detail">
                        <span class="label">Location:</span> {notification.metadata['location']}
                    </div>
                """
            if 'camera' in notification.metadata:
                html += f"""
                    <div class="detail">
                        <span class="label">Camera:</span> {notification.metadata['camera']}
                    </div>
                """

        html += f"""
                    <div class="detail" style="margin-top: 20px;">
                        <p>{notification.message}</p>
                    </div>
        """

        if notification.image_path:
            html += """
                    <div style="margin-top: 20px; text-align: center;">
                        <img src="cid:incident_image" style="max-width: 100%; height: auto;" />
                    </div>
            """

        html += """
                </div>
                <div class="footer">
                    <p>Incident Detection System - Automated Alert</p>
                </div>
            </div>
        </body>
        </html>
        """

        return html


class WebhookChannel(NotificationChannel):
    """Webhook notification channel"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.url = config.get('url')
        self.method = config.get('method', 'POST').upper()
        self.headers = config.get('headers', {})
        self.auth_token = config.get('auth_token')

    def validate_config(self) -> bool:
        """Validate webhook configuration"""
        return bool(self.url)

    async def send(self, notification: Notification) -> bool:
        """Send webhook notification"""
        if not self.validate_config():
            logger.error("Webhook: Invalid configuration")
            return False

        try:
            # Prepare payload
            payload = {
                'incident_id': notification.incident_id,
                'type': notification.incident_type,
                'confidence': notification.confidence,
                'message': notification.message,
                'timestamp': notification.timestamp.isoformat(),
                'metadata': notification.metadata or {}
            }

            # Add auth header if token provided
            headers = self.headers.copy()
            if self.auth_token:
                headers['Authorization'] = f'Bearer {self.auth_token}'

            headers['Content-Type'] = 'application/json'

            # Send request
            if self.method == 'POST':
                response = requests.post(
                    self.url,
                    json=payload,
                    headers=headers,
                    timeout=10
                )
            elif self.method == 'PUT':
                response = requests.put(
                    self.url,
                    json=payload,
                    headers=headers,
                    timeout=10
                )
            else:
                logger.error(f"Webhook: Unsupported method {self.method}")
                return False

            return response.status_code in [200, 201, 202, 204]

        except Exception as e:
            logger.error(f"Webhook error: {e}")
            return False


class SMSChannel(NotificationChannel):
    """SMS notification channel (Twilio)"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.account_sid = config.get('account_sid')
        self.auth_token = config.get('auth_token')
        self.from_number = config.get('from_number')
        self.to_numbers = config.get('to_numbers', [])

    def validate_config(self) -> bool:
        """Validate SMS configuration"""
        return bool(
            self.account_sid and
            self.auth_token and
            self.from_number and
            self.to_numbers
        )

    async def send(self, notification: Notification) -> bool:
        """Send SMS notification"""
        if not self.validate_config():
            logger.error("SMS: Invalid configuration")
            return False

        try:
            from twilio.rest import Client

            client = Client(self.account_sid, self.auth_token)

            # Format message
            message = f"ALERT: {notification.incident_type}\n"
            message += f"Confidence: {notification.confidence:.0%}\n"
            message += f"Time: {notification.timestamp.strftime('%H:%M:%S')}"

            # Send to all numbers
            success = True
            for to_number in self.to_numbers:
                try:
                    client.messages.create(
                        body=message,
                        from_=self.from_number,
                        to=to_number
                    )
                except Exception as e:
                    logger.error(f"SMS error for {to_number}: {e}")
                    success = False

            return success

        except ImportError:
            logger.error("SMS: Twilio library not installed")
            return False
        except Exception as e:
            logger.error(f"SMS error: {e}")
            return False


class NotificationManager:
    """Centralized notification manager"""

    def __init__(self, db_path: str = "notifications.db"):
        self.db_path = db_path
        self.channels: Dict[str, NotificationChannel] = {}
        self.config = NotificationConfig()
        self.last_notification_time: Dict[str, datetime] = {}
        self.notification_count_per_hour: Dict[str, List[datetime]] = defaultdict(list)
        self.init_database()

    def init_database(self):
        """Initialize database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id INTEGER,
                incident_type TEXT,
                message TEXT,
                confidence REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                channels TEXT,
                status TEXT,
                image_path TEXT,
                metadata TEXT
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS notification_config (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_name TEXT UNIQUE,
                config TEXT,
                enabled BOOLEAN DEFAULT 1,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def configure_channel(self, channel_name: str, config: Dict):
        """Configure notification channel"""
        channel_map = {
            'telegram': TelegramChannel,
            'discord': DiscordChannel,
            'email': EmailChannel,
            'webhook': WebhookChannel,
            'sms': SMSChannel
        }

        if channel_name.lower() not in channel_map:
            logger.error(f"Unknown channel: {channel_name}")
            return False

        try:
            channel_class = channel_map[channel_name.lower()]
            channel = channel_class(config)

            if not channel.validate_config():
                logger.error(f"Invalid configuration for {channel_name}")
                return False

            self.channels[channel_name.lower()] = channel

            # Save to database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('''
                INSERT OR REPLACE INTO notification_config (channel_name, config, enabled)
                VALUES (?, ?, ?)
            ''', (channel_name.lower(), json.dumps(config), config.get('enabled', True)))

            conn.commit()
            conn.close()

            logger.info(f"Configured channel: {channel_name}")
            return True

        except Exception as e:
            logger.error(f"Error configuring {channel_name}: {e}")
            return False

    def load_configurations(self):
        """Load channel configurations from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('SELECT channel_name, config, enabled FROM notification_config')
        rows = cursor.fetchall()
        conn.close()

        for channel_name, config_json, enabled in rows:
            if enabled:
                config = json.loads(config_json)
                self.configure_channel(channel_name, config)

    def should_send_notification(self, incident_type: str) -> bool:
        """Check if notification should be sent based on cooldown and rate limits"""
        now = datetime.now()

        # Check cooldown
        if incident_type in self.last_notification_time:
            time_since_last = (now - self.last_notification_time[incident_type]).total_seconds()
            if time_since_last < self.config.cooldown_seconds:
                logger.info(f"Cooldown active for {incident_type}")
                return False

        # Check rate limit
        one_hour_ago = now - timedelta(hours=1)
        self.notification_count_per_hour[incident_type] = [
            t for t in self.notification_count_per_hour[incident_type]
            if t > one_hour_ago
        ]

        if len(self.notification_count_per_hour[incident_type]) >= self.config.rate_limit_per_hour:
            logger.info(f"Rate limit exceeded for {incident_type}")
            return False

        return True

    async def send_notification(
        self,
        incident_id: int,
        incident_type: str,
        message: str,
        confidence: float,
        image_path: Optional[str] = None,
        metadata: Optional[Dict] = None,
        channels: Optional[List[str]] = None
    ) -> bool:
        """Send notification through configured channels"""

        # Check if should send
        if not self.should_send_notification(incident_type):
            return False

        # Check minimum confidence
        if confidence < self.config.min_confidence:
            logger.info(f"Confidence {confidence} below threshold {self.config.min_confidence}")
            return False

        # Check incident type filter
        if self.config.incident_types and incident_type not in self.config.incident_types:
            logger.info(f"Incident type {incident_type} not in filter")
            return False

        # Determine channels
        if channels is None:
            channels = self.config.channels or list(self.channels.keys())

        # Create notification
        notification = Notification(
            id=0,
            incident_id=incident_id,
            incident_type=incident_type,
            message=message,
            confidence=confidence,
            timestamp=datetime.now(),
            channels=channels,
            status='pending',
            image_path=image_path,
            metadata=metadata
        )

        # Save to database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO notifications (
                incident_id, incident_type, message, confidence,
                channels, status, image_path, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            incident_id, incident_type, message, confidence,
            json.dumps(channels), 'pending', image_path,
            json.dumps(metadata) if metadata else None
        ))

        notification.id = cursor.lastrowid
        conn.commit()
        conn.close()

        # Send through each channel
        success = False
        for channel_name in channels:
            if channel_name not in self.channels:
                logger.warning(f"Channel not configured: {channel_name}")
                continue

            channel = self.channels[channel_name]
            if not channel.enabled:
                continue

            try:
                result = await channel.send(notification)
                if result:
                    success = True
                    logger.info(f"Sent notification via {channel_name}")
                else:
                    logger.error(f"Failed to send via {channel_name}")
            except Exception as e:
                logger.error(f"Error sending via {channel_name}: {e}")

        # Update status
        status = 'sent' if success else 'failed'
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            'UPDATE notifications SET status = ? WHERE id = ?',
            (status, notification.id)
        )
        conn.commit()
        conn.close()

        # Update tracking
        if success:
            self.last_notification_time[incident_type] = datetime.now()
            self.notification_count_per_hour[incident_type].append(datetime.now())

        return success

    def get_notification_history(
        self,
        limit: int = 100,
        status: Optional[str] = None
    ) -> List[Dict]:
        """Get notification history"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = "SELECT * FROM notifications"
        params = []

        if status:
            query += " WHERE status = ?"
            params.append(status)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        history = []
        for row in rows:
            history.append({
                'id': row[0],
                'incident_id': row[1],
                'incident_type': row[2],
                'message': row[3],
                'confidence': row[4],
                'timestamp': row[5],
                'channels': json.loads(row[6]),
                'status': row[7],
                'image_path': row[8],
                'metadata': json.loads(row[9]) if row[9] else None
            })

        return history
