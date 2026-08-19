"""
download_camera_samples.py

מוריד תמונה אחת (עדכנית) מכל אחת מכמה מצלמות **שונות**, פרושות על פני
כל רשימת-המצלמות שיש ב-S3 -- כדי לקבל מדגם מגוון של איך חותמת-הזמן
נראית/יושבת בסוגי-מצלמות שונים, בלי שאת צריכה לזהות בעצמך "מה זה דגם".

עצמאי לגמרי -- לא תלוי בשום קובץ אחר חוץ מ-boto3 (וקבועי BUCKET/REGION,
שאפשר גם להעתיק ידנית אם צריך).

כל התמונות נשמרות לתיקייה מקומית osd_position_samples/, עם שם-קובץ
שהוא ה-camera_id עצמו (כדי שיהיה ברור איזו תמונה שייכת לאיזו מצלמה).

אחרי ההרצה: פשוט מעלים את **כל תוכן התיקייה** osd_position_samples/
בהודעה אחת -- אין צורך לבחור/לסנן בעצמך.

הרצה:
    python download_camera_samples.py
    python download_camera_samples.py --count 30   # ברירת מחדל: 20
"""

import os
import re
import argparse

import boto3
from botocore.config import Config

BUCKET = "alarem-snapshots"
REGION = "il-central-1"
SNAPSHOT_PREFIX = "snapshots/"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "osd_position_samples")

# אלפאנומרי מלא (לא רק hex) -- כדי לתפוס את כל פורמטי-שם-המצלמה שראינו
# (DS-7632NI-..., X1620230628..., 38-24-F1-03-AF-82, וכו')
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


def _pick_spread(items, wanted):
    if len(items) <= wanted:
        return items
    step = len(items) / wanted
    return [items[int(i * step)] for i in range(wanted)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    s3 = boto3.client(
        "s3", region_name=REGION,
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}),
    )

    print("מגלה מצלמות...")
    camera_prefixes = discover_camera_prefixes(s3)
    print(f"נמצאו {len(camera_prefixes)} מצלמות.")

    # ממיינים כדי שהפיזור יהיה משמעותי (לא סדר-גילוי אקראי) -- שמות
    # דומים (אותו דגם) נוטים להיות קרובים אלפביתית, אז פיזור-אחיד
    # על הרשימה הממוינת נותן גיוון סביר בין "משפחות" שונות.
    items = sorted(camera_prefixes.items())
    chosen = _pick_spread(items, args.count)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved = 0
    for camera_id, prefix in chosen:
        try:
            response = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=1)
            contents = response.get("Contents", [])
            if not contents:
                print(f"  [!] {camera_id}: אין תמונות זמינות, מדלג.")
                continue
            key = contents[0]["Key"]
            safe_name = camera_id.replace("/", "_")
            local_path = os.path.join(OUTPUT_DIR, f"{safe_name}.jpg")
            s3.download_file(BUCKET, key, local_path)
            print(f"  {camera_id}: נשמר -> {local_path}")
            saved += 1
        except Exception as e:
            print(f"  [!] {camera_id}: נכשל ({e.__class__.__name__}: {e})")

    print(f"\nהסתיים. {saved} תמונות-מדגם נשמרו בתיקייה: {OUTPUT_DIR}")
    print("עכשיו: פשוט העלי את כל התוכן של התיקייה הזו כאן, בהודעה אחת.")


if __name__ == "__main__":
    main()