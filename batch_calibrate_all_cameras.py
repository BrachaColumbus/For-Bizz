"""
batch_calibrate_all_cameras.py

מריץ את calibrate_camera.py פעם אחת על כל מצלמה שנמצאת ב-S3 -- לא ידנית
אחת-אחת. מגלה את רשימת המצלמות בשיטה מהירה (בלי לסרוק את כל הבאקט),
לוקח תמונה אחת מייצגת לכל מצלמה, ומריץ עליה את כיול-הג'מיני.

מדלג אוטומטית על מצלמות שכבר יש להן calibration.json קיים -- כדי שאפשר
יהיה להריץ את זה שוב בעתיד (למשל אחרי שנוספה מצלמה חדשה) בלי לכייל
מחדש הכל.

הרצה:
    python batch_calibrate_all_cameras.py
"""

import os
import re
import json
import boto3

from calibrate_camera import calibrate  # שימוש חוזר באותה פונקציית כיול

BUCKET = "alarem-snapshots"
REGION = "il-central-1"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "calibrations")
CAMERA_CACHE_FILE = os.path.join(SCRIPT_DIR, "known_cameras_cache.json")
SNAPSHOT_BASE_PREFIX = "snapshots/"
TEMP_IMAGE_PATH = "_tmp_calibration_image.jpg"


def discover_camera_prefixes_fast(s3, bucket, base_prefix=SNAPSHOT_BASE_PREFIX) -> dict:
    """
    מגלה את כל המצלמות (MAC + ערוץ) בלי לסרוק אף תמונה -- דרך Delimiter
    של S3, שמחזיר קבוצות בלי לעבור על קבצים בפועל. מהיר גם עם מיליוני
    תמונות בבאקט.
    """
    camera_prefixes = {}
    paginator = s3.get_paginator("list_objects_v2")

    mac_prefixes = []
    for page in paginator.paginate(Bucket=bucket, Prefix=base_prefix, Delimiter="_"):
        for cp in page.get("CommonPrefixes", []):
            mac_prefixes.append(cp["Prefix"])

    for mac_prefix in mac_prefixes:
        for page in paginator.paginate(Bucket=bucket, Prefix=mac_prefix, Delimiter="_"):
            for cp in page.get("CommonPrefixes", []):
                full_prefix = cp["Prefix"]
                m = re.match(r"^(?:.+/)?([0-9A-Fa-f-]+)_(\d+)_$", full_prefix)
                if m:
                    mac, channel = m.groups()
                    cam_id = f"{mac}_ch{channel}"
                    camera_prefixes[cam_id] = full_prefix

    with open(CAMERA_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(camera_prefixes, f, ensure_ascii=False, indent=2)

    return camera_prefixes


def load_camera_cache():
    if os.path.exists(CAMERA_CACHE_FILE):
        with open(CAMERA_CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return None


def get_candidate_keys(s3, bucket, prefix, max_candidates=12):
    """מביא כמה שמות קבצי תמונה (לא רק אחד) תחת ה-prefix של המצלמה הזו --
    כדי ש-calibrate() יוכל לנסות כמה עד שנמצאת תמונה עם עוגן אמין."""
    response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=max_candidates)
    contents = response.get("Contents", [])
    return [obj["Key"] for obj in contents]


def main():
    s3 = boto3.client("s3", region_name=REGION)

    camera_prefixes = load_camera_cache()
    if camera_prefixes is None:
        print("מגלה מצלמות (מהיר)...")
        camera_prefixes = discover_camera_prefixes_fast(s3, BUCKET)
    print(f"נמצאו {len(camera_prefixes)} מצלמות.")

    succeeded, skipped, failed = 0, 0, 0

    for camera_id, prefix in camera_prefixes.items():
        json_path = os.path.join(OUTPUT_DIR, camera_id, "calibration.json")
        if os.path.exists(json_path):
            skipped += 1
            continue

        keys = get_candidate_keys(s3, BUCKET, prefix)
        if not keys:
            print(f"{camera_id}: אין תמונות זמינות -- מדלג.")
            failed += 1
            continue

        local_paths = []
        for i, key in enumerate(keys):
            local_path = f"_tmp_calibration_image_{i}.jpg"
            try:
                s3.download_file(BUCKET, key, local_path)
                local_paths.append(local_path)
            except Exception as e:
                print(f"  [!] נכשל בהורדת {key}: {e}")

        try:
            result = calibrate(local_paths, camera_id)
            if result is not None:
                print(f"{camera_id}: הצליח.")
                succeeded += 1
            else:
                failed += 1
        except Exception as e:
            print(f"{camera_id}: נכשל ({e.__class__.__name__}: {e})")
            failed += 1
        finally:
            for p in local_paths:
                if os.path.exists(p):
                    os.remove(p)

    print(f"\nהסתיים. הצליחו: {succeeded} | דולגו (כבר קיימים): {skipped} | נכשלו: {failed}")


if __name__ == "__main__":
    main()