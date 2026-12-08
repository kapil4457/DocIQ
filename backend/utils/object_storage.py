import os
import math
import logging

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

logger = logging.getLogger("app.utils.object_storage")

ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID")
ACCESS_KEY = os.getenv("R2_ACCESS_KEY_ID")
SECRET_KEY = os.getenv("R2_SECRET_ACCESS_KEY")
BUCKET_NAME = os.getenv("R2_BUCKET_NAME")
CHUNK_SIZE = int(os.getenv("R2_OBJECT_CHUNK_SIZE", "0"))

# R2 is S3-compatible; R2_ENDPOINT_URL points the same client at any
# S3-compatible store (e.g. MinIO for local dev/CI). When set, the R2
# ACCOUNT_ID is not needed — the override endpoint is authoritative.
ENDPOINT_OVERRIDE = os.getenv("R2_ENDPOINT_URL")
ENDPOINT = ENDPOINT_OVERRIDE or f"https://{ACCOUNT_ID}.r2.cloudflarestorage.com"
REGION = "auto"
PRESIGN_EXPIRY_SECONDS = int(os.getenv("R2_PRESIGN_EXPIRY_SECONDS", "3600"))
MAX_PRESIGN_EXPIRY_SECONDS = 604800

# Configuration is validated LAZILY (at call time), not at import: a module
# that merely imports this one (e.g. the version-diff service in unit tests,
# or any code path that never touches R2) must not crash when R2 env vars are
# absent â€” CI has no credentials. Real R2 calls surface a clear error instead.
_s3_client = None


def _require_r2() -> None:
    missing = [
        name for name, value in [
            ("R2_ACCESS_KEY_ID", ACCESS_KEY),
            ("R2_SECRET_ACCESS_KEY", SECRET_KEY),
            ("R2_BUCKET_NAME", BUCKET_NAME),
        ] if not value
    ]
    if not ENDPOINT_OVERRIDE and not ACCOUNT_ID:
        missing.append("R2_ACCOUNT_ID (or R2_ENDPOINT_URL for an S3-compatible store)")
    if missing:
        raise RuntimeError(f"R2 is not configured â€” missing env: {', '.join(missing)}")


def _client():
    global _s3_client
    if _s3_client is None:
        _require_r2()
        if not 1 <= PRESIGN_EXPIRY_SECONDS <= MAX_PRESIGN_EXPIRY_SECONDS:
            raise RuntimeError(
                f"R2 presign expiry must be between 1 and {MAX_PRESIGN_EXPIRY_SECONDS} seconds"
            )
        _s3_client = boto3.client(
            "s3",
            endpoint_url=ENDPOINT,
            aws_access_key_id=ACCESS_KEY,
            aws_secret_access_key=SECRET_KEY,
            region_name=REGION,
            config=Config(signature_version="s3v4"),
        )
    return _s3_client


def ensure_bucket() -> None:
    try:
        _client().head_bucket(Bucket=BUCKET_NAME)
        logger.info("Bucket exists", extra={"extra_data": {"bucket": BUCKET_NAME}})
        return
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "")
        if error_code not in ("404", "NoSuchBucket", "NotFound"):
            logger.error(
                "Bucket check failed, skipping auto-creation (token may lack bucket-admin permissions)",
                extra={"extra_data": {"bucket": BUCKET_NAME, "errorCode": error_code}},
                exc_info=True,
            )
            return
    try:
        _client().create_bucket(Bucket=BUCKET_NAME)
        logger.info("Bucket created", extra={"extra_data": {"bucket": BUCKET_NAME}})
    except ClientError:
        logger.error("Failed to create bucket", extra={"extra_data": {"bucket": BUCKET_NAME}}, exc_info=True)
        raise

    apply_cors_configuration()


def apply_cors_configuration() -> None:
    """Browsers PUT parts directly to R2 with presigned URLs; without a bucket CORS
    policy the preflight fails and the upload never starts. ETag must be exposed so
    the browser can read it for the complete call."""
    cors_origins = [
        origin.strip()
        for origin in os.getenv("R2_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
        if origin.strip()
    ]
    cors_config = {
        "CORSRules": [
            {
                "AllowedOrigins": cors_origins,
                "AllowedMethods": ["PUT", "GET"],
                "AllowedHeaders": ["*"],
                "ExposeHeaders": ["ETag"],
                "MaxAgeSeconds": 3600,
            }
        ]
    }
    try:
        _client().put_bucket_cors(Bucket=BUCKET_NAME, CORSConfiguration=cors_config)
        logger.info(
            "Bucket CORS policy applied",
            extra={"extra_data": {"bucket": BUCKET_NAME, "allowedOrigins": cors_origins}},
        )
    except ClientError:
        logger.warning(
            "Could not set bucket CORS policy (token may lack bucket-admin permissions). "
            "Browser uploads will fail until CORS is configured in the Cloudflare dashboard.",
            extra={"extra_data": {"bucket": BUCKET_NAME}},
            exc_info=True,
        )


def build_object_url(object_key: str) -> str:
    return f"{ENDPOINT}/{BUCKET_NAME}/{object_key}"


def download_url(object_key: str, filename: str) -> str:
    return _client().generate_presigned_url(
        ClientMethod="get_object",
        Params={
            "Bucket": BUCKET_NAME,
            "Key": object_key,
            "ResponseContentDisposition": f'attachment; filename="{filename}"',
        },
        ExpiresIn=PRESIGN_EXPIRY_SECONDS,
    )


def _presign_part_urls(object_key: str, upload_id: str, total_parts: int) -> list:
    part_urls = []
    for part_num in range(1, total_parts + 1):
        url = _client().generate_presigned_url(
            ClientMethod="upload_part",
            Params={
                "Bucket": BUCKET_NAME,
                "Key": object_key,
                "UploadId": upload_id,
                "PartNumber": part_num,
            },
            ExpiresIn=PRESIGN_EXPIRY_SECONDS,
        )
        part_urls.append({"partNumber": part_num, "url": url})
    return part_urls


def _total_parts(file_size_bytes: int) -> int:
    total = max(1, math.ceil(file_size_bytes / (CHUNK_SIZE * 1024 * 1024)))
    if total > 10000:
        raise ValueError(f"file_size_bytes requires {total} parts, exceeds R2 limit of 10000")
    return total


def start_upload(object_key: str, file_size_bytes: int) -> dict:
    if file_size_bytes <= 0:
        raise ValueError("file_size_bytes must be greater than zero")

    total_parts = _total_parts(file_size_bytes)

    try:
        multipart_upload = _client().create_multipart_upload(Bucket=BUCKET_NAME, Key=object_key)
    except ClientError:
        logger.error(
            "Failed to create multipart upload",
            extra={"extra_data": {"objectKey": object_key, "fileSizeBytes": file_size_bytes}},
            exc_info=True,
        )
        raise

    upload_id = multipart_upload["UploadId"]
    logger.info(
        "Multipart upload created",
        extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id, "totalParts": total_parts}},
    )

    try:
        part_urls = _presign_part_urls(object_key, upload_id, total_parts)
    except ClientError:
        abort_upload(object_key, upload_id)
        logger.error(
            "Failed to generate presigned part URLs, multipart upload aborted",
            extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id}},
            exc_info=True,
        )
        raise

    return {
        "uploadId": upload_id,
        "objectKey": object_key,
        "chunkSize": CHUNK_SIZE,
        "partUrls": part_urls,
    }


def resume_part_urls(object_key: str, upload_id: str, file_size_bytes: int) -> dict:
    """Re-issue presigned part URLs for an existing multipart upload, without creating a new
    one. Used to replay a register request with the same idempotency key; previously issued
    URLs may have expired."""
    if file_size_bytes <= 0:
        raise ValueError("file_size_bytes must be greater than zero")

    total_parts = _total_parts(file_size_bytes)
    part_urls = _presign_part_urls(object_key, upload_id, total_parts)
    logger.info(
        "Presigned part URLs re-issued for existing multipart upload",
        extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id, "totalParts": total_parts}},
    )
    return {
        "uploadId": upload_id,
        "objectKey": object_key,
        "chunkSize": CHUNK_SIZE,
        "partUrls": part_urls,
    }


def head_object_etag(object_key: str) -> str | None:
    try:
        head = _client().head_object(Bucket=BUCKET_NAME, Key=object_key)
    except ClientError:
        logger.warning(
            "Object head failed",
            extra={"extra_data": {"objectKey": object_key}},
            exc_info=True,
        )
        return None
    return head["ETag"].strip('"')


def abort_upload(object_key: str, upload_id: str) -> None:
    try:
        _client().abort_multipart_upload(Bucket=BUCKET_NAME, Key=object_key, UploadId=upload_id)
        logger.info(
            "Multipart upload aborted",
            extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id}},
        )
    except ClientError:
        logger.error(
            "Failed to abort multipart upload",
            extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id}},
            exc_info=True,
        )


def delete_object(object_key: str) -> None:
    try:
        _client().delete_object(Bucket=BUCKET_NAME, Key=object_key)
        logger.info("Object deleted", extra={"extra_data": {"objectKey": object_key}})
    except ClientError:
        logger.error(
            "Failed to delete object",
            extra={"extra_data": {"objectKey": object_key}},
            exc_info=True,
        )
        raise


def finish_upload(object_key: str, upload_id: str, uploaded_parts: list) -> dict:
    if not uploaded_parts:
        abort_upload(object_key, upload_id)
        raise ValueError("No uploaded parts provided")

    sorted_parts = sorted(uploaded_parts, key=lambda part: part["PartNumber"])

    try:
        result = _client().complete_multipart_upload(
            Bucket=BUCKET_NAME,
            Key=object_key,
            UploadId=upload_id,
            MultipartUpload={"Parts": sorted_parts},
        )
    except ClientError:
        logger.error(
            "Failed to complete multipart upload",
            extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id, "partCount": len(sorted_parts)}},
            exc_info=True,
        )
        raise

    try:
        head = _client().head_object(Bucket=BUCKET_NAME, Key=object_key)
    except ClientError:
        logger.error(
            "Completed upload but object head failed",
            extra={"extra_data": {"objectKey": object_key, "uploadId": upload_id}},
            exc_info=True,
        )
        raise

    final_url = build_object_url(object_key)
    logger.info(
        "Multipart upload completed",
        extra={"extra_data": {
            "objectKey": object_key,
            "uploadId": upload_id,
            "partCount": len(sorted_parts),
            "objectSize": head["ContentLength"],
            "objectEtag": head["ETag"],
            "finalUrl": final_url,
        }},
    )
    return {
        "finalUrl": final_url,
        "fileSize": head["ContentLength"],
        "etag": head["ETag"].strip('"'),
    }


def move_object(source_key: str, destination_key: str) -> None:
    """Move an object from source_key to destination_key via copy + delete.
    R2 doesn't have a native move, so we copy then delete source."""
    try:
        copy_source = {"Bucket": BUCKET_NAME, "Key": source_key}
        _client().copy(copy_source, BUCKET_NAME, destination_key)
        _client().delete_object(Bucket=BUCKET_NAME, Key=source_key)
        logger.info(
            "Object moved",
            extra={"extra_data": {"sourceKey": source_key, "destinationKey": destination_key}},
        )
    except ClientError:
        logger.error(
            "Failed to move object",
            extra={"extra_data": {"sourceKey": source_key, "destinationKey": destination_key}},
            exc_info=True,
        )
        raise


# Hard byte cap for one `get_object_bytes` read. Canonical JSON snapshots
# are tens of KB; a multi-GB object must never be streamed into memory whole.
MAX_OBJECT_BYTES = int(os.getenv("R2_MAX_OBJECT_BYTES", str(8 * 1024 * 1024)))
_READ_CHUNK = 256 * 1024


def get_object_bytes(object_key: str, *, max_bytes: int | None = None) -> bytes | None:
    """Download one object's bytes (small artifacts: canonical JSON
    snapshots, ingestion summaries). Returns None when the object doesn't
    exist; raises ObjectStorageError when it is larger than the configured
    byte cap (`max_bytes`, default R2_MAX_OBJECT_BYTES) or the storage
    layer failed — an oversized/unreadable object must never be mistaken
    for a missing one.

    The body is closed on every path (context-managed) and read in bounded
    chunks up to the cap, so a hostile/huge object cannot pin a connection
    or exhaust memory."""
    byte_cap = MAX_OBJECT_BYTES if max_bytes is None else int(max_bytes)
    try:
        response = _client().get_object(Bucket=BUCKET_NAME, Key=object_key)
    except ClientError as exc:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        if code in ("NoSuchKey", "404"):
            return None
        logger.error(
            "Failed to download object", exc_info=True,
            extra={"extra_data": {"objectKey": object_key}},
        )
        from core.exception_handler import ObjectStorageError

        raise ObjectStorageError("Object storage could not serve the request") from exc
    body = response.get("Body")
    if body is None:
        return None
    try:
        buffer = bytearray()
        while True:
            chunk = body.read(_READ_CHUNK)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > byte_cap:
                logger.error(
                    "Object exceeds the download byte cap",
                    extra={"extra_data": {
                        "objectKey": object_key,
                        "capBytes": byte_cap,
                    }},
                )
                from core.exception_handler import ObjectStorageError

                raise ObjectStorageError(
                    f"Object {object_key[:80]} is too large to download "
                    f"(cap {byte_cap} bytes)"
                )
        return bytes(buffer)
    finally:
        try:
            body.close()
        except Exception as exc:  # noqa: BLE001 — close must never raise out
            logger.debug("Object body close failed: %s", exc)


def get_storage_folder(status: str) -> str:
    """Map document version status to storage folder."""
    mapping = {
        "pending": "pending",               # Temporary uploads in progress
        "uploaded": "unprocessed",          # Upload complete, awaiting security scan
        "security_pending": "unprocessed",  # Queued for security checks
        "security_running": "unprocessed",  # Security checks in progress
        "security_failed": "quarantined",   # Security failed
        "processing_failed": "quarantined", # Processing failed
        "ingesting": "unprocessed",
        "available": "safe",                # Security passed, ready for use
        "quarantined": "quarantined",       # Security failed (legacy)
        "aborted": "unprocessed",
    }
    return mapping.get(status, "unprocessed")


def build_object_key(org_id: str, document_id: str, version_id: str, status: str) -> str:
    """Build object key with status-based folder prefix."""
    folder = get_storage_folder(status)
    return f"{folder}/{org_id}/{document_id}/{version_id}"

