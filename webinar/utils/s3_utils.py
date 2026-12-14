import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import boto3

# Dataset paths in this repo predate the S3 move and are rooted at
# 's3_data/From-Algo/' (the GCS-era layout). In the bucket the same tree lives
# under S3_KEY_PREFIX, so that root is swapped when building the object key.
# The local cache layout is unchanged, so caches populated in the GCS era
# still hit.
_LEGACY_ROOT = "s3_data/From-Algo/"
S3_BUCKET = "tensorleap-assets"
S3_KEY_PREFIX = "private-datasets/webinar/"
# local cache namespace, unchanged from the GCS era so old caches still hit
CACHE_DIR = "webinar-datasets"


def _cache_roots() -> List[Path]:
    roots = []
    if os.getenv("WEBINAR_DATA_DIR"):
        roots.append(Path(os.environ["WEBINAR_DATA_DIR"]))
    # A Tensorleap server mounts the host's data dir into its pods at the same path,
    # so data downloaded there on the host is visible to the dataset parse.
    roots.append(Path("/home/ubuntu/tensorleap/data") / CACHE_DIR)
    roots.append(Path(os.getenv("HOME")) / "Tensorleap_data_3" / CACHE_DIR)
    return roots


def _download(cloud_file_path: str, local_file_path: Optional[str] = None) -> Path:
    cloud_file_path = str(cloud_file_path)
    if local_file_path is None:
        roots = _cache_roots()
        for root in roots:
            if (root / cloud_file_path).exists():
                return root / cloud_file_path
        local_file_path = roots[-1] / cloud_file_path
    local_file_path = Path(local_file_path)

    # check if the file already exists at the specified local path
    if local_file_path.exists():
        return local_file_path

    local_file_path.parent.mkdir(parents=True, exist_ok=True)

    key = cloud_file_path
    if key.startswith(_LEGACY_ROOT):
        key = key[len(_LEGACY_ROOT):]
    key = S3_KEY_PREFIX + key

    _s3_client().download_file(S3_BUCKET, key, str(local_file_path))
    return local_file_path


@lru_cache()
def _s3_client():
    # Default credential chain: env vars, shared config (AWS_PROFILE), or an
    # attached role. No key file required.
    return boto3.client("s3")
