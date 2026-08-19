"""
batch_build_osd_masks.py

בונה מסכת-OSD (זיהוי-צורה+יציבות-מיקום, ראו calibrate_osd_mask.py) לכל
מצלמה שעדיין אין לה אחת -- לא ידנית אחת-אחת, ולא תלוי בהצטברות-אקראית
של alert_frames_tmp מהרצות process_real_alerts.py.

לכל מצלמה: מביא עד 60 שמות-קבצים מה-S3 (רשימה בלבד, זול), ובוחר מתוכם
FRAMES_WANTED (ברירת-מחדל 10, מעל המינימום 6) **פרושים על פני הרשימה
כולה** (לא רצופים) -- כדי למקסם את הסיכוי שכל תו בחותמת-הזמן ייתפס
כ"יציב" (מופיע באותו מקום ברוב הפריימים) וגם כדי להימנע ממקרה שבו
כל הפריימים נלקחים מאותה שעה/סצנה-סטטית (למשל חניון עם מכוניות שלא
זזות, שראינו בעבר שיכול לבלבל את בדיקת-היציבות).

מריץ כמה מצלמות במקביל (thread pool) כדי לסיים תוך דקות, לא שעות.
מדלג אוטומטית על מצלמה שכבר יש לה מסכה שמורה או שכבר סומנה
"לא-אמינה" (build_osd_mask_from_frames החזיר None בעבר).

הרצה:
    python batch_build_osd_masks.py
    python batch_build_osd_masks.py --workers 12   # ברירת מחדל: 8
    python batch_build_osd_masks.py --frames 12    # ברירת מחדל: 10
"""

import os
import re
import argparse
import threading

import boto3
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor, as_completed

from calibrate_osd_mask import (
    build_osd_mask_from_frames, save_osd_mask, osd_mask_path,
    MIN_FRAMES_FOR_CALIBRATION,
)

BUCKET = "alarem-snapshots"
REGION = "il-central-1"
SNAPSHOT_PREFIX = "snapshots/"

FRAMES_WANTED = 10          # מעל המינימום (6) -- יותר פריימים = בדיקת-יציבות
                             # משמעותית יותר, פחות רגישה למקרה-קצה בודד
CANDIDATES_TO_LIST = 60      # כמה שמות-קבצים לבקש מ-S3 לפני שבוחרים מתוכם
DEFAULT_WORKERS = 8

print_lock = threading.Lock()


def _safe_print(msg):
    with print_lock:
        print(msg)


# אלפאנומרי מלא (לא רק hex) -- ראו history: רג'קס-hex-בלבד תפס בעבר רק
# 161/2,120 מצלמות (רק פורמט-MAC), פספס פורמטים כמו DS-7632NI-..., NF66407CQ64F
_CAMERA_PREFIX_RE = re.compile(r"^(?:.+/)?([0-9A-Za-z-]+)_(\d+)_$")


def discover_camera_prefixes(s3, bucket=BUCKET, base_prefix=SNAPSHOT_PREFIX):
    """מגלה את כל המצלמות (MAC/ID + ערוץ) בלי לסרוק אף תמונה בפועל."""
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
                m = _CAMERA_PREFIX_RE.match(full_prefix)
                if m:
                    mac, channel = m.groups()
                    cam_id = f"{mac}_ch{channel}"
                    camera_prefixes[cam_id] = full_prefix

    return camera_prefixes


def _pick_spread_keys(keys, wanted):
    """
    בוחר `wanted` מפתחות מתוך הרשימה, **פרושים** על פני כולה (לא רצופים) --
    כדי שהתמונות שנבחרות יהיו רחוקות-בזמן זו מזו ככל האפשר (S3 מחזיר
    בסדר כרונולוגי, אז פיזור-אחיד על הרשימה = פיזור-אחיד בזמן).
    """
    if len(keys) <= wanted:
        return keys
    step = len(keys) / wanted
    return [keys[int(i * step)] for i in range(wanted)]


def _process_one_camera(s3, camera_id, prefix, frames_wanted):
    mask_path = osd_mask_path(camera_id)
    if os.path.exists(mask_path):
        return camera_id, "skipped (מסכה כבר קיימת)"
    if os.path.exists(mask_path + ".unreliable"):
        return camera_id, "skipped (כבר סומנה לא-אמינה בעבר)"

    try:
        response = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=CANDIDATES_TO_LIST)
    except Exception as e:
        return camera_id, f"failed (רשימת-קבצים: {e.__class__.__name__}: {e})"

    keys = [obj["Key"] for obj in response.get("Contents", [])]
    if len(keys) < MIN_FRAMES_FOR_CALIBRATION:
        return camera_id, f"failed (רק {len(keys)} תמונות זמינות, נדרשות {MIN_FRAMES_FOR_CALIBRATION})"

    chosen_keys = _pick_spread_keys(keys, frames_wanted)

    local_paths = []
    safe_cam = camera_id.replace("/", "_")
    for i, key in enumerate(chosen_keys):
        local_path = f"_tmp_osd_{safe_cam}_{i}.jpg"
        try:
            s3.download_file(BUCKET, key, local_path)
            local_paths.append(local_path)
        except Exception as e:
            _safe_print(f"  [!] {camera_id}: נכשל בהורדת {key}: {e}")

    if len(local_paths) < MIN_FRAMES_FOR_CALIBRATION:
        for p in local_paths:
            if os.path.exists(p):
                os.remove(p)
        return camera_id, f"failed (רק {len(local_paths)} הורדות הצליחו)"

    try:
        mask = build_osd_mask_from_frames(local_paths)
        if mask is None:
            os.makedirs(os.path.dirname(mask_path), exist_ok=True)
            with open(mask_path + ".unreliable", "w") as f:
                f.write("build_osd_mask_from_frames returned None -- no stable text region found")
            return camera_id, "rejected (לא נמצא אזור-טקסט יציב אמין -- נופל להיוריסטיקה הישנה)"
        save_osd_mask(camera_id, mask)
        return camera_id, "succeeded"
    except Exception as e:
        return camera_id, f"failed ({e.__class__.__name__}: {e})"
    finally:
        for p in local_paths:
            if os.path.exists(p):
                os.remove(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--frames", type=int, default=FRAMES_WANTED)
    args = parser.parse_args()

    s3 = boto3.client(
        "s3", region_name=REGION,
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}),
    )

    print("מגלה מצלמות (רג'קס מתוקן -- תופס את כל הפורמטים, לא רק MAC)...")
    camera_prefixes = discover_camera_prefixes(s3)
    print(f"נמצאו {len(camera_prefixes)} מצלמות. מריץ עם {args.workers} workers במקביל, "
          f"{args.frames} פריימים-פרושים-בזמן לכל מצלמה...")

    succeeded, skipped, rejected, failed = 0, 0, 0, 0
    total = len(camera_prefixes)
    done = 0

    def _worker(item):
        camera_id, prefix = item
        thread_s3 = boto3.client(
            "s3", region_name=REGION,
            config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}),
        )
        return _process_one_camera(thread_s3, camera_id, prefix, args.frames)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_worker, item): item[0] for item in camera_prefixes.items()}
        for future in as_completed(futures):
            camera_id = futures[future]
            try:
                cam_id, status = future.result()
            except Exception as e:
                cam_id, status = camera_id, f"failed (שגיאה בלתי-צפויה: {e})"

            done += 1
            if status.startswith("succeeded"):
                succeeded += 1
            elif status.startswith("skipped"):
                skipped += 1
            elif status.startswith("rejected"):
                rejected += 1
            else:
                failed += 1

            if not status.startswith("skipped"):
                _safe_print(f"  [{done}/{total}] {cam_id}: {status}")
            elif done % 200 == 0:
                _safe_print(f"  [{done}/{total}] ...ממשיך (רובן דולגו, כבר קיימת מסכה)...")

    print(f"\nהסתיים. הצליחו: {succeeded} | דולגו (כבר קיימת מסכה/מסומנת): {skipped} | "
          f"נדחו (לא נמצא אזור-יציב אמין): {rejected} | נכשלו (שגיאה/מעט-תמונות): {failed}")


if __name__ == "__main__":
    main()
