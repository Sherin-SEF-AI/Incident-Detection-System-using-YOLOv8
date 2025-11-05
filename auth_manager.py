"""
Authentication and Authorization Manager
User management, role-based access control, and session management
"""

import sqlite3
import hashlib
import secrets
import jwt
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
import json
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Role(Enum):
    """User roles"""
    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"
    ANALYST = "analyst"


class Permission(Enum):
    """System permissions"""
    VIEW_INCIDENTS = "view_incidents"
    CREATE_INCIDENTS = "create_incidents"
    DELETE_INCIDENTS = "delete_incidents"
    MANAGE_CAMERAS = "manage_cameras"
    VIEW_CAMERAS = "view_cameras"
    MANAGE_USERS = "manage_users"
    MANAGE_SETTINGS = "manage_settings"
    EXPORT_DATA = "export_data"
    VIEW_ANALYTICS = "view_analytics"
    MANAGE_NOTIFICATIONS = "manage_notifications"
    VIEW_RECORDINGS = "view_recordings"
    DELETE_RECORDINGS = "delete_recordings"


# Role-Permission mapping
ROLE_PERMISSIONS = {
    Role.ADMIN: [p for p in Permission],  # All permissions
    Role.OPERATOR: [
        Permission.VIEW_INCIDENTS,
        Permission.CREATE_INCIDENTS,
        Permission.VIEW_CAMERAS,
        Permission.MANAGE_CAMERAS,
        Permission.VIEW_ANALYTICS,
        Permission.VIEW_RECORDINGS,
        Permission.EXPORT_DATA
    ],
    Role.ANALYST: [
        Permission.VIEW_INCIDENTS,
        Permission.VIEW_CAMERAS,
        Permission.VIEW_ANALYTICS,
        Permission.EXPORT_DATA,
        Permission.VIEW_RECORDINGS
    ],
    Role.VIEWER: [
        Permission.VIEW_INCIDENTS,
        Permission.VIEW_CAMERAS,
        Permission.VIEW_RECORDINGS
    ]
}


@dataclass
class User:
    """User dataclass"""
    id: int
    username: str
    email: str
    role: Role
    created_at: datetime
    last_login: Optional[datetime] = None
    enabled: bool = True
    full_name: Optional[str] = None
    metadata: Optional[Dict] = None


@dataclass
class Session:
    """Session dataclass"""
    id: str
    user_id: int
    token: str
    created_at: datetime
    expires_at: datetime
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None


class AuthManager:
    """Authentication and authorization manager"""

    def __init__(self, db_path: str = "auth.db", jwt_secret: str = None):
        self.db_path = db_path
        self.jwt_secret = jwt_secret or secrets.token_urlsafe(32)
        self.token_expiry_hours = 24
        self.init_database()

    def init_database(self):
        """Initialize database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL,
                full_name TEXT,
                enabled BOOLEAN DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                metadata TEXT
            )
        ''')

        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                token TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                ip_address TEXT,
                user_agent TEXT,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')

        # Audit log table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                action TEXT NOT NULL,
                resource TEXT,
                details TEXT,
                ip_address TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')

        # Create default admin user if not exists
        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'")
        if cursor.fetchone()[0] == 0:
            self._create_default_admin(cursor)

        conn.commit()
        conn.close()

    def _create_default_admin(self, cursor):
        """Create default admin user"""
        username = "admin"
        password = "admin123"  # Should be changed on first login
        email = "admin@incident-detection.local"

        salt = secrets.token_hex(16)
        password_hash = self._hash_password(password, salt)

        cursor.execute('''
            INSERT INTO users (username, email, password_hash, salt, role, full_name)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (username, email, password_hash, salt, Role.ADMIN.value, "System Administrator"))

        logger.info("Created default admin user (username: admin, password: admin123)")

    def _hash_password(self, password: str, salt: str) -> str:
        """Hash password with salt"""
        return hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt.encode('utf-8'),
            100000
        ).hex()

    def create_user(
        self,
        username: str,
        email: str,
        password: str,
        role: Role,
        full_name: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> Optional[int]:
        """Create new user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Check if user exists
            cursor.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?",
                (username, email)
            )
            if cursor.fetchone():
                logger.error(f"User {username} or email {email} already exists")
                conn.close()
                return None

            # Create user
            salt = secrets.token_hex(16)
            password_hash = self._hash_password(password, salt)

            cursor.execute('''
                INSERT INTO users (
                    username, email, password_hash, salt, role, full_name, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                username, email, password_hash, salt, role.value, full_name,
                json.dumps(metadata) if metadata else None
            ))

            user_id = cursor.lastrowid
            conn.commit()
            conn.close()

            logger.info(f"Created user: {username} (ID: {user_id})")
            return user_id

        except Exception as e:
            logger.error(f"Error creating user: {e}")
            return None

    def authenticate(self, username: str, password: str, ip_address: Optional[str] = None) -> Optional[str]:
        """Authenticate user and return JWT token"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Get user
            cursor.execute(
                "SELECT * FROM users WHERE username = ? AND enabled = 1",
                (username,)
            )
            user_row = cursor.fetchone()

            if not user_row:
                logger.warning(f"Authentication failed for {username}: User not found")
                self._log_audit(None, "LOGIN_FAILED", "authentication", f"User {username} not found", ip_address)
                conn.close()
                return None

            # Verify password
            password_hash = self._hash_password(password, user_row['salt'])
            if password_hash != user_row['password_hash']:
                logger.warning(f"Authentication failed for {username}: Invalid password")
                self._log_audit(user_row['id'], "LOGIN_FAILED", "authentication", "Invalid password", ip_address)
                conn.close()
                return None

            # Update last login
            cursor.execute(
                "UPDATE users SET last_login = ? WHERE id = ?",
                (datetime.now().isoformat(), user_row['id'])
            )

            # Create session
            session_id = secrets.token_urlsafe(32)
            expires_at = datetime.now() + timedelta(hours=self.token_expiry_hours)

            # Create JWT token
            token_payload = {
                'user_id': user_row['id'],
                'username': user_row['username'],
                'role': user_row['role'],
                'session_id': session_id,
                'exp': expires_at.timestamp()
            }
            token = jwt.encode(token_payload, self.jwt_secret, algorithm='HS256')

            # Store session
            cursor.execute('''
                INSERT INTO sessions (id, user_id, token, expires_at, ip_address)
                VALUES (?, ?, ?, ?, ?)
            ''', (session_id, user_row['id'], token, expires_at.isoformat(), ip_address))

            conn.commit()
            conn.close()

            logger.info(f"User {username} authenticated successfully")
            self._log_audit(user_row['id'], "LOGIN_SUCCESS", "authentication", None, ip_address)

            return token

        except Exception as e:
            logger.error(f"Authentication error: {e}")
            return None

    def verify_token(self, token: str) -> Optional[Dict]:
        """Verify JWT token and return user info"""
        try:
            # Decode token
            payload = jwt.decode(token, self.jwt_secret, algorithms=['HS256'])

            # Check if session exists and is valid
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute('''
                SELECT s.*, u.username, u.role, u.enabled
                FROM sessions s
                JOIN users u ON s.user_id = u.id
                WHERE s.id = ? AND s.token = ? AND s.expires_at > ?
            ''', (payload['session_id'], token, datetime.now().isoformat()))

            session_row = cursor.fetchone()
            conn.close()

            if not session_row:
                logger.warning("Invalid or expired session")
                return None

            if not session_row['enabled']:
                logger.warning(f"User {session_row['username']} is disabled")
                return None

            return {
                'user_id': session_row['user_id'],
                'username': session_row['username'],
                'role': Role(session_row['role']),
                'session_id': session_row['id']
            }

        except jwt.ExpiredSignatureError:
            logger.warning("Token expired")
            return None
        except jwt.InvalidTokenError as e:
            logger.warning(f"Invalid token: {e}")
            return None
        except Exception as e:
            logger.error(f"Token verification error: {e}")
            return None

    def logout(self, token: str) -> bool:
        """Logout user and invalidate session"""
        try:
            # Verify token first
            user_info = self.verify_token(token)
            if not user_info:
                return False

            # Delete session
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute("DELETE FROM sessions WHERE id = ?", (user_info['session_id'],))
            conn.commit()
            conn.close()

            logger.info(f"User {user_info['username']} logged out")
            self._log_audit(user_info['user_id'], "LOGOUT", "authentication")

            return True

        except Exception as e:
            logger.error(f"Logout error: {e}")
            return False

    def has_permission(self, token: str, permission: Permission) -> bool:
        """Check if user has specific permission"""
        user_info = self.verify_token(token)
        if not user_info:
            return False

        role = user_info['role']
        return permission in ROLE_PERMISSIONS.get(role, [])

    def get_user(self, user_id: int) -> Optional[User]:
        """Get user by ID"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
            row = cursor.fetchone()
            conn.close()

            if not row:
                return None

            return User(
                id=row['id'],
                username=row['username'],
                email=row['email'],
                role=Role(row['role']),
                created_at=datetime.fromisoformat(row['created_at']),
                last_login=datetime.fromisoformat(row['last_login']) if row['last_login'] else None,
                enabled=bool(row['enabled']),
                full_name=row['full_name'],
                metadata=json.loads(row['metadata']) if row['metadata'] else None
            )

        except Exception as e:
            logger.error(f"Error getting user: {e}")
            return None

    def list_users(self) -> List[User]:
        """List all users"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM users ORDER BY created_at DESC")
            rows = cursor.fetchall()
            conn.close()

            users = []
            for row in rows:
                users.append(User(
                    id=row['id'],
                    username=row['username'],
                    email=row['email'],
                    role=Role(row['role']),
                    created_at=datetime.fromisoformat(row['created_at']),
                    last_login=datetime.fromisoformat(row['last_login']) if row['last_login'] else None,
                    enabled=bool(row['enabled']),
                    full_name=row['full_name'],
                    metadata=json.loads(row['metadata']) if row['metadata'] else None
                ))

            return users

        except Exception as e:
            logger.error(f"Error listing users: {e}")
            return []

    def update_user(self, user_id: int, **kwargs) -> bool:
        """Update user information"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Build update query
            allowed_fields = ['email', 'role', 'full_name', 'enabled', 'metadata']
            updates = []
            values = []

            for field, value in kwargs.items():
                if field in allowed_fields:
                    if field == 'role' and isinstance(value, Role):
                        value = value.value
                    elif field == 'metadata' and value is not None:
                        value = json.dumps(value)

                    updates.append(f"{field} = ?")
                    values.append(value)

            if not updates:
                conn.close()
                return False

            values.append(user_id)
            query = f"UPDATE users SET {', '.join(updates)} WHERE id = ?"

            cursor.execute(query, values)
            conn.commit()
            conn.close()

            logger.info(f"Updated user {user_id}")
            return True

        except Exception as e:
            logger.error(f"Error updating user: {e}")
            return False

    def change_password(self, user_id: int, old_password: str, new_password: str) -> bool:
        """Change user password"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Get user
            cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
            user_row = cursor.fetchone()

            if not user_row:
                conn.close()
                return False

            # Verify old password
            old_password_hash = self._hash_password(old_password, user_row['salt'])
            if old_password_hash != user_row['password_hash']:
                conn.close()
                logger.warning(f"Password change failed for user {user_id}: Invalid old password")
                return False

            # Set new password
            new_salt = secrets.token_hex(16)
            new_password_hash = self._hash_password(new_password, new_salt)

            cursor.execute(
                "UPDATE users SET password_hash = ?, salt = ? WHERE id = ?",
                (new_password_hash, new_salt, user_id)
            )

            conn.commit()
            conn.close()

            logger.info(f"Password changed for user {user_id}")
            self._log_audit(user_id, "PASSWORD_CHANGED", "user")

            return True

        except Exception as e:
            logger.error(f"Error changing password: {e}")
            return False

    def delete_user(self, user_id: int) -> bool:
        """Delete user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Delete sessions
            cursor.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

            # Delete user
            cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))

            conn.commit()
            conn.close()

            logger.info(f"Deleted user {user_id}")
            return True

        except Exception as e:
            logger.error(f"Error deleting user: {e}")
            return False

    def _log_audit(
        self,
        user_id: Optional[int],
        action: str,
        resource: Optional[str] = None,
        details: Optional[str] = None,
        ip_address: Optional[str] = None
    ):
        """Log audit entry"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO audit_log (user_id, action, resource, details, ip_address)
                VALUES (?, ?, ?, ?, ?)
            ''', (user_id, action, resource, details, ip_address))

            conn.commit()
            conn.close()

        except Exception as e:
            logger.error(f"Error logging audit: {e}")

    def get_audit_log(
        self,
        user_id: Optional[int] = None,
        action: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """Get audit log entries"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            query = "SELECT * FROM audit_log WHERE 1=1"
            params = []

            if user_id:
                query += " AND user_id = ?"
                params.append(user_id)

            if action:
                query += " AND action = ?"
                params.append(action)

            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()
            conn.close()

            return [dict(row) for row in rows]

        except Exception as e:
            logger.error(f"Error getting audit log: {e}")
            return []
