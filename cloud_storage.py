"""
Cloud Storage Integration
Support for AWS S3, Azure Blob Storage, Google Cloud Storage
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import mimetypes


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CloudStorageProvider(ABC):
    """Abstract base class for cloud storage providers"""

    def __init__(self, config: Dict):
        self.config = config
        self.enabled = config.get('enabled', True)

    @abstractmethod
    def upload_file(self, local_path: str, remote_path: str, metadata: Optional[Dict] = None) -> bool:
        """Upload file to cloud storage"""
        pass

    @abstractmethod
    def download_file(self, remote_path: str, local_path: str) -> bool:
        """Download file from cloud storage"""
        pass

    @abstractmethod
    def delete_file(self, remote_path: str) -> bool:
        """Delete file from cloud storage"""
        pass

    @abstractmethod
    def list_files(self, prefix: str = "") -> List[str]:
        """List files in cloud storage"""
        pass

    @abstractmethod
    def get_file_url(self, remote_path: str, expiry_seconds: int = 3600) -> Optional[str]:
        """Get presigned URL for file"""
        pass

    @abstractmethod
    def validate_config(self) -> bool:
        """Validate storage configuration"""
        pass


class AWSS3Provider(CloudStorageProvider):
    """AWS S3 storage provider"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.bucket_name = config.get('bucket_name')
        self.region = config.get('region', 'us-east-1')
        self.access_key = config.get('access_key')
        self.secret_key = config.get('secret_key')
        self.endpoint_url = config.get('endpoint_url')  # For S3-compatible storage
        self.client = None

        if self.validate_config():
            self._init_client()

    def validate_config(self) -> bool:
        """Validate S3 configuration"""
        return bool(self.bucket_name and self.access_key and self.secret_key)

    def _init_client(self):
        """Initialize S3 client"""
        try:
            import boto3

            self.client = boto3.client(
                's3',
                region_name=self.region,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                endpoint_url=self.endpoint_url
            )

            # Test connection
            self.client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Connected to S3 bucket: {self.bucket_name}")

        except ImportError:
            logger.error("boto3 library not installed. Install with: pip install boto3")
            self.client = None
        except Exception as e:
            logger.error(f"Failed to initialize S3 client: {e}")
            self.client = None

    def upload_file(self, local_path: str, remote_path: str, metadata: Optional[Dict] = None) -> bool:
        """Upload file to S3"""
        if not self.client:
            logger.error("S3 client not initialized")
            return False

        try:
            extra_args = {}

            # Add metadata
            if metadata:
                extra_args['Metadata'] = {k: str(v) for k, v in metadata.items()}

            # Set content type
            content_type, _ = mimetypes.guess_type(local_path)
            if content_type:
                extra_args['ContentType'] = content_type

            # Upload
            self.client.upload_file(
                local_path,
                self.bucket_name,
                remote_path,
                ExtraArgs=extra_args
            )

            logger.info(f"Uploaded {local_path} to S3://{self.bucket_name}/{remote_path}")
            return True

        except Exception as e:
            logger.error(f"S3 upload error: {e}")
            return False

    def download_file(self, remote_path: str, local_path: str) -> bool:
        """Download file from S3"""
        if not self.client:
            return False

        try:
            # Create directory if needed
            Path(local_path).parent.mkdir(parents=True, exist_ok=True)

            self.client.download_file(
                self.bucket_name,
                remote_path,
                local_path
            )

            logger.info(f"Downloaded S3://{self.bucket_name}/{remote_path} to {local_path}")
            return True

        except Exception as e:
            logger.error(f"S3 download error: {e}")
            return False

    def delete_file(self, remote_path: str) -> bool:
        """Delete file from S3"""
        if not self.client:
            return False

        try:
            self.client.delete_object(
                Bucket=self.bucket_name,
                Key=remote_path
            )

            logger.info(f"Deleted S3://{self.bucket_name}/{remote_path}")
            return True

        except Exception as e:
            logger.error(f"S3 delete error: {e}")
            return False

    def list_files(self, prefix: str = "") -> List[str]:
        """List files in S3 bucket"""
        if not self.client:
            return []

        try:
            response = self.client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix
            )

            if 'Contents' in response:
                return [obj['Key'] for obj in response['Contents']]
            return []

        except Exception as e:
            logger.error(f"S3 list error: {e}")
            return []

    def get_file_url(self, remote_path: str, expiry_seconds: int = 3600) -> Optional[str]:
        """Get presigned URL for S3 file"""
        if not self.client:
            return None

        try:
            url = self.client.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': self.bucket_name,
                    'Key': remote_path
                },
                ExpiresIn=expiry_seconds
            )

            return url

        except Exception as e:
            logger.error(f"S3 presigned URL error: {e}")
            return None


class AzureBlobProvider(CloudStorageProvider):
    """Azure Blob Storage provider"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.account_name = config.get('account_name')
        self.account_key = config.get('account_key')
        self.container_name = config.get('container_name')
        self.connection_string = config.get('connection_string')
        self.client = None

        if self.validate_config():
            self._init_client()

    def validate_config(self) -> bool:
        """Validate Azure configuration"""
        return bool(
            self.container_name and
            (self.connection_string or (self.account_name and self.account_key))
        )

    def _init_client(self):
        """Initialize Azure Blob client"""
        try:
            from azure.storage.blob import BlobServiceClient

            if self.connection_string:
                blob_service_client = BlobServiceClient.from_connection_string(
                    self.connection_string
                )
            else:
                blob_service_client = BlobServiceClient(
                    account_url=f"https://{self.account_name}.blob.core.windows.net",
                    credential=self.account_key
                )

            self.client = blob_service_client.get_container_client(self.container_name)
            logger.info(f"Connected to Azure container: {self.container_name}")

        except ImportError:
            logger.error("Azure storage library not installed. Install with: pip install azure-storage-blob")
            self.client = None
        except Exception as e:
            logger.error(f"Failed to initialize Azure client: {e}")
            self.client = None

    def upload_file(self, local_path: str, remote_path: str, metadata: Optional[Dict] = None) -> bool:
        """Upload file to Azure Blob Storage"""
        if not self.client:
            return False

        try:
            blob_client = self.client.get_blob_client(remote_path)

            with open(local_path, 'rb') as data:
                blob_client.upload_blob(
                    data,
                    overwrite=True,
                    metadata=metadata
                )

            logger.info(f"Uploaded {local_path} to Azure://{self.container_name}/{remote_path}")
            return True

        except Exception as e:
            logger.error(f"Azure upload error: {e}")
            return False

    def download_file(self, remote_path: str, local_path: str) -> bool:
        """Download file from Azure Blob Storage"""
        if not self.client:
            return False

        try:
            Path(local_path).parent.mkdir(parents=True, exist_ok=True)

            blob_client = self.client.get_blob_client(remote_path)

            with open(local_path, 'wb') as file:
                data = blob_client.download_blob()
                file.write(data.readall())

            logger.info(f"Downloaded Azure://{self.container_name}/{remote_path} to {local_path}")
            return True

        except Exception as e:
            logger.error(f"Azure download error: {e}")
            return False

    def delete_file(self, remote_path: str) -> bool:
        """Delete file from Azure Blob Storage"""
        if not self.client:
            return False

        try:
            blob_client = self.client.get_blob_client(remote_path)
            blob_client.delete_blob()

            logger.info(f"Deleted Azure://{self.container_name}/{remote_path}")
            return True

        except Exception as e:
            logger.error(f"Azure delete error: {e}")
            return False

    def list_files(self, prefix: str = "") -> List[str]:
        """List files in Azure container"""
        if not self.client:
            return []

        try:
            blobs = self.client.list_blobs(name_starts_with=prefix)
            return [blob.name for blob in blobs]

        except Exception as e:
            logger.error(f"Azure list error: {e}")
            return []

    def get_file_url(self, remote_path: str, expiry_seconds: int = 3600) -> Optional[str]:
        """Get SAS URL for Azure blob"""
        if not self.client:
            return None

        try:
            from azure.storage.blob import generate_blob_sas, BlobSasPermissions
            from datetime import datetime, timedelta

            blob_client = self.client.get_blob_client(remote_path)

            sas_token = generate_blob_sas(
                account_name=self.account_name,
                container_name=self.container_name,
                blob_name=remote_path,
                account_key=self.account_key,
                permission=BlobSasPermissions(read=True),
                expiry=datetime.utcnow() + timedelta(seconds=expiry_seconds)
            )

            url = f"{blob_client.url}?{sas_token}"
            return url

        except Exception as e:
            logger.error(f"Azure SAS URL error: {e}")
            return None


class GoogleCloudProvider(CloudStorageProvider):
    """Google Cloud Storage provider"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.bucket_name = config.get('bucket_name')
        self.credentials_path = config.get('credentials_path')
        self.project_id = config.get('project_id')
        self.client = None
        self.bucket = None

        if self.validate_config():
            self._init_client()

    def validate_config(self) -> bool:
        """Validate GCS configuration"""
        return bool(self.bucket_name and self.credentials_path)

    def _init_client(self):
        """Initialize GCS client"""
        try:
            from google.cloud import storage

            # Set credentials
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = self.credentials_path

            self.client = storage.Client(project=self.project_id)
            self.bucket = self.client.bucket(self.bucket_name)

            logger.info(f"Connected to GCS bucket: {self.bucket_name}")

        except ImportError:
            logger.error("Google Cloud Storage library not installed. Install with: pip install google-cloud-storage")
            self.client = None
        except Exception as e:
            logger.error(f"Failed to initialize GCS client: {e}")
            self.client = None

    def upload_file(self, local_path: str, remote_path: str, metadata: Optional[Dict] = None) -> bool:
        """Upload file to GCS"""
        if not self.bucket:
            return False

        try:
            blob = self.bucket.blob(remote_path)

            if metadata:
                blob.metadata = metadata

            blob.upload_from_filename(local_path)

            logger.info(f"Uploaded {local_path} to GCS://{self.bucket_name}/{remote_path}")
            return True

        except Exception as e:
            logger.error(f"GCS upload error: {e}")
            return False

    def download_file(self, remote_path: str, local_path: str) -> bool:
        """Download file from GCS"""
        if not self.bucket:
            return False

        try:
            Path(local_path).parent.mkdir(parents=True, exist_ok=True)

            blob = self.bucket.blob(remote_path)
            blob.download_to_filename(local_path)

            logger.info(f"Downloaded GCS://{self.bucket_name}/{remote_path} to {local_path}")
            return True

        except Exception as e:
            logger.error(f"GCS download error: {e}")
            return False

    def delete_file(self, remote_path: str) -> bool:
        """Delete file from GCS"""
        if not self.bucket:
            return False

        try:
            blob = self.bucket.blob(remote_path)
            blob.delete()

            logger.info(f"Deleted GCS://{self.bucket_name}/{remote_path}")
            return True

        except Exception as e:
            logger.error(f"GCS delete error: {e}")
            return False

    def list_files(self, prefix: str = "") -> List[str]:
        """List files in GCS bucket"""
        if not self.bucket:
            return []

        try:
            blobs = self.bucket.list_blobs(prefix=prefix)
            return [blob.name for blob in blobs]

        except Exception as e:
            logger.error(f"GCS list error: {e}")
            return []

    def get_file_url(self, remote_path: str, expiry_seconds: int = 3600) -> Optional[str]:
        """Get signed URL for GCS file"""
        if not self.bucket:
            return None

        try:
            blob = self.bucket.blob(remote_path)

            url = blob.generate_signed_url(
                version="v4",
                expiration=timedelta(seconds=expiry_seconds),
                method="GET"
            )

            return url

        except Exception as e:
            logger.error(f"GCS signed URL error: {e}")
            return None


class CloudStorageManager:
    """Unified cloud storage manager"""

    def __init__(self, config_path: Optional[str] = None):
        self.providers: Dict[str, CloudStorageProvider] = {}
        self.default_provider: Optional[str] = None

        if config_path and Path(config_path).exists():
            self.load_config(config_path)

    def load_config(self, config_path: str):
        """Load configuration from JSON file"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)

            self.default_provider = config.get('default_provider')

            # Configure providers
            for provider_name, provider_config in config.get('providers', {}).items():
                if not provider_config.get('enabled', True):
                    continue

                if provider_name == 'aws_s3':
                    provider = AWSS3Provider(provider_config)
                elif provider_name == 'azure_blob':
                    provider = AzureBlobProvider(provider_config)
                elif provider_name == 'google_cloud':
                    provider = GoogleCloudProvider(provider_config)
                else:
                    logger.warning(f"Unknown provider: {provider_name}")
                    continue

                if provider.validate_config():
                    self.providers[provider_name] = provider
                    logger.info(f"Configured provider: {provider_name}")

        except Exception as e:
            logger.error(f"Error loading cloud storage config: {e}")

    def configure_provider(self, provider_name: str, config: Dict):
        """Configure a specific provider"""
        provider_map = {
            'aws_s3': AWSS3Provider,
            'azure_blob': AzureBlobProvider,
            'google_cloud': GoogleCloudProvider
        }

        if provider_name not in provider_map:
            logger.error(f"Unknown provider: {provider_name}")
            return False

        try:
            provider = provider_map[provider_name](config)
            if provider.validate_config():
                self.providers[provider_name] = provider
                return True
            return False

        except Exception as e:
            logger.error(f"Error configuring {provider_name}: {e}")
            return False

    def upload_incident_image(
        self,
        local_path: str,
        incident_id: int,
        timestamp: datetime,
        provider_name: Optional[str] = None
    ) -> Optional[str]:
        """Upload incident image to cloud storage"""
        provider_name = provider_name or self.default_provider

        if not provider_name or provider_name not in self.providers:
            logger.error("No valid provider available")
            return None

        # Generate remote path
        date_str = timestamp.strftime('%Y/%m/%d')
        filename = Path(local_path).name
        remote_path = f"incidents/{date_str}/incident_{incident_id}_{filename}"

        # Metadata
        metadata = {
            'incident_id': str(incident_id),
            'timestamp': timestamp.isoformat(),
            'upload_time': datetime.now().isoformat()
        }

        # Upload
        provider = self.providers[provider_name]
        if provider.upload_file(local_path, remote_path, metadata):
            return remote_path

        return None

    def get_incident_image_url(
        self,
        remote_path: str,
        expiry_seconds: int = 3600,
        provider_name: Optional[str] = None
    ) -> Optional[str]:
        """Get URL for incident image"""
        provider_name = provider_name or self.default_provider

        if not provider_name or provider_name not in self.providers:
            return None

        provider = self.providers[provider_name]
        return provider.get_file_url(remote_path, expiry_seconds)
