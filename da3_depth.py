"""
da3_depth.py

מחליף את midas_depth.py. במקום להריץ MiDaS מקומית (עומק *יחסי* בלבד),
קורא ל-API בתשלום של Replicate שמריץ את DA3METRIC-LARGE (Depth Anything 3,
ByteDance) -- מודל עומק ייעודי (לא Gemini, לא VLM כללי) שמחזיר ישירות
מפת עומק **מטרית** (במטרים אמיתיים) לכל פיקסל, בקריאת API אחת.

ההבדל המהותי מול MiDaS: אין יותר "עומק יחסי" שצריך לכייל בעזרת שני
עוגנים סמנטיים -- הפלט כבר במטרים. זה מבטל לגמרי את שלב הכיול הליניארי
(m, c) ואת חציית-האפס שגרמה למרחקים אבסורדיים בגרסה הקודמת.

שימוש:
    from da3_depth import compute_metric_depth_map, sample_depth_at, sample_depth_in_polygon
    depth_map = compute_metric_depth_map(image_path)  # -> numpy array (H,W), ערכים במטרים
    # depth_map[y, x] -- מרחק אמיתי במטרים באותו פיקסל (גדול יותר = רחוק יותר --
    # **הפוך** מהקונבנציה של MiDaS, ששם גדול יותר = קרוב יותר!)

חשוב -- עדכון: התיעוד הרשמי (README של המודל ב-Replicate) כן מפרסם נוסחת
פענוח מדויקת: `meters = pixel_value * scale_m_per_unit + offset_m`. הקוד
למטה משתמש בה כברירת מחדל, ונופל לשיטת min/max הישנה (משוערת) רק אם
השדות האלה חסרים בפלט בפועל. עדיין מומלץ להריץ
verify_decode_against_known_distance() פעם אחת על תמונה עם מרחק ידוע,
כבדיקת-שפיות לפני הרצה על נפח גדול.
"""

import os
import io

import numpy as np
from PIL import Image
import replicate

MODEL_SLUG = "david20321/depth-anything-v3-metric-large:e3523ab17a5e6f0e279933a6afdde67efe130bb9e7753cafc52a4b082257f46b"
# ^ גרסה מוצמדת (pinned) -- אושר בבדיקה ישירה: owner/name בלבד (בלי גרסה)
# החזיר 404 עקבי גם כש-client.models.get() הראה שהמודל קיים; עם הגרסה
# המוצמדת ה-404 נעלם (הפכה לטיימאאוט של cold-boot, לא שגיאת "לא נמצא").
# ⚠️ ה-id הזה שייך לגרסה הנוכחית (מ-2026-02-19) -- אם המודל יתעדכן
# בעתיד ותהיה גרסה חדשה, ייתכן שיהיה צריך לעדכן את ה-id הזה שוב
# (client.models.get(owner/name).latest_version.id).


def _get_client():
    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        raise RuntimeError(
            "לא נמצא REPLICATE_API_TOKEN בסביבה -- נדרש כדי לקרוא ל-DA3METRIC-LARGE "
            "(שירות בתשלום-לפי-קריאה דרך Replicate)."
        )
    # timeout בינוני לכל בקשה בודדת (30 שניה) -- מספיק, כי עכשיו כל בקשה
    # בפני עצמה קצרה (create/reload), לא ממתינה לסיום כל התהליך כמו
    # שהיה עם client.run(). ההמתנה לתוצאה עצמה מנוהלת בלולאת ה-polling.
    return replicate.Client(api_token=token, timeout=30.0)


def _run_da3metric(image_path):
    """
    קורא ל-API של Replicate על תמונה בודדת, מחזיר את מילון הפלט הגולמי.

    בכוונה **לא** משתמשים ב-client.run() (שפותח חיבור HTTP אחד ארוך
    וממתין עליו לתשובה) -- זה בדיוק סוג החיבור שנטפרי נוטה לנתק, גם עם
    timeout ארוך מוגדר בקוד. במקום זה: יוצרים prediction (בקשה קצרה,
    חוזרת מיד), ואז שואלים שוב כל כמה שניות אם מוכן (עוד בקשות קצרות
    ונפרדות) -- שום חיבור בודד לא נשאר פתוח יותר משניות בודדות.
    """
    import time as _time

    client = _get_client()
    version_id = MODEL_SLUG.split(":", 1)[1]
    print("    שולח את הקובץ ל-Replicate (create)...")
    with open(image_path, "rb") as f:
        prediction = client.predictions.create(
            version=version_id,
            input={"image": f, "return_raw_depth": True},
        )
    print(f"    נוצר, id={prediction.id}, status={prediction.status} -- מתחיל polling...")

    max_wait_seconds = 300
    poll_interval = 3
    waited = 0
    while prediction.status not in ("succeeded", "failed", "canceled"):
        if waited >= max_wait_seconds:
            raise RuntimeError(f"timeout אחרי {max_wait_seconds} שניות, status={prediction.status}")
        _time.sleep(poll_interval)
        waited += poll_interval
        prediction.reload()
        print(f"    [{waited}s] status={prediction.status}")

    if prediction.status != "succeeded":
        raise RuntimeError(f"prediction נכשל: status={prediction.status}, error={prediction.error}")

    output = prediction.output

    # replicate.run יכול להחזיר dict או אובייקט עם שדות -- מתמודדים עם שניהם,
    # כדי לא להיות תלויים בגרסת ה-SDK.
    def _field(obj, name):
        if isinstance(obj, dict):
            return obj.get(name)
        return getattr(obj, name, None)

    depth_npz = _field(output, "depth_npz")
    depth_png = _field(output, "depth_png")
    # השדות הרשמיים לפענוח מדויק (מתועדים ב-README של המודל): scale_m_per_unit
    # ו-offset_m. depth_min_m/depth_max_m עדיין קיימים אבל הם רק "טווח בפועל
    # (percentile 1-99)" למידע, לא נוסחת-הפענוח -- לכן מעדיפים scale/offset
    # כשהם קיימים, ונופלים לשיטת min/max הישנה רק אם הם חסרים.
    scale_m_per_unit = _field(output, "scale_m_per_unit")
    offset_m = _field(output, "offset_m")
    depth_min_m = _field(output, "depth_min_m")
    depth_max_m = _field(output, "depth_max_m")

    # depth_npz עדיף עשרות מונים: מספרים גולמיים (float32, מטרים) בלי שום
    # ניחוש-פענוח. depth_png התברר בבדיקה בפועל כתמונת-תצוגה צבעונית
    # (RGBA) ולא נתונים גולמיים -- לכן הוא רק גיבוי אם depth_npz חסר.
    if depth_npz is not None:
        return ("npz", depth_npz), {}
    if depth_png is None:
        raise RuntimeError(
            f"תשובת ה-API לא הכילה depth_npz וגם לא depth_png. התקבל: {output!r}"
        )
    if scale_m_per_unit is not None and offset_m is not None:
        return ("png", depth_png), {"scale": float(scale_m_per_unit), "offset": float(offset_m)}
    if depth_min_m is not None and depth_max_m is not None:
        return ("png", depth_png), {"min_m": float(depth_min_m), "max_m": float(depth_max_m)}
    raise RuntimeError(
        f"תשובת ה-API לא הכילה לא scale_m_per_unit/offset_m ולא depth_min_m/"
        f"depth_max_m. התקבל: {output!r}"
    )


def _decode_depth_output(kind_and_ref, decode_params):
    """
    ממיר את פלט ה-API לערכי מטרים בפועל (numpy array (H,W)).
    - "npz": קובץ float32 גולמי, כבר במטרים -- אין שום פענוח, רק טעינה.
    - "png": תמונת-תצוגה צבעונית (RGBA) -- נופלים לזה רק אם depth_npz חסר;
      לוקחים ערוץ בודד (אדום) ומפעילים עליו scale/offset או min/max, אבל
      זו הערכה גסה בהרבה מ-npz ולא מומלץ להסתמך עליה לטווח ארוך.
    """
    kind, ref = kind_and_ref
    if hasattr(ref, "read"):
        raw_bytes = ref.read()
    else:
        import urllib.request
        with urllib.request.urlopen(str(ref)) as resp:
            raw_bytes = resp.read()

    if kind == "npz":
        npz = np.load(io.BytesIO(raw_bytes))
        # שם המערך בפנים לא מתועד במפורש -- לוקחים את המערך היחיד/הראשון בקובץ
        key = list(npz.keys())[0]
        return npz[key].astype(np.float64)

    img = Image.open(io.BytesIO(raw_bytes))
    arr = np.array(img).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]  # ערוץ בודד -- ראו אזהרה בדוקסטרינג

    if "scale" in decode_params:
        return arr * decode_params["scale"] + decode_params["offset"]

    depth_min_m, depth_max_m = decode_params["min_m"], decode_params["max_m"]
    if arr.max() <= 1.0:
        # חלק ממודלים מחזירים float 0-1 גולמי ולא 16-bit -- מטפלים בשני המקרים
        normalized = arr
    else:
        normalized = arr / 65535.0

    metric_depth = depth_min_m + normalized * (depth_max_m - depth_min_m)
    return metric_depth


def compute_metric_depth_map(image_path):
    """
    image_path: נתיב לקובץ תמונה על הדיסק.
    מחזיר: numpy array (H,W) -- מרחק אמיתי במטרים לכל פיקסל.
    שימו לב: גדול יותר = **רחוק** יותר (הפוך מ-MiDaS).
    """
    depth_ref, decode_params = _run_da3metric(image_path)
    return _decode_depth_output(depth_ref, decode_params)


def sample_depth_at(depth_map, x, y):
    """דגימת ערך העומק (במטרים) בנקודה ספציפית, עם החלקה קלה מסביב."""
    h, w = depth_map.shape
    x, y = int(round(x)), int(round(y))
    x0, x1 = max(0, x - 2), min(w, x + 3)
    y0, y1 = max(0, y - 2), min(h, y + 3)
    return float(np.median(depth_map[y0:y1, x0:x1]))


def sample_depth_in_polygon(depth_map, polygon_points):
    """
    מחזיר (min_dist_m, max_dist_m) בתוך פוליגון נתון -- קוונטילים 2%-98%
    (עמיד יותר לרעש בודד מ-min/max גולמי).
    """
    import cv2
    h, w = depth_map.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(polygon_points, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    values = depth_map[mask.astype(bool)]
    if values.size == 0:
        return None, None
    return float(np.percentile(values, 2)), float(np.percentile(values, 98))


def verify_decode_against_known_distance(image_path, x_px, y_px, known_distance_m, tolerance_ratio=0.25):
    """
    כלי בדיקה חד-פעמי (לא חלק מהזרימה הרגילה): מריץ את המודל על תמונה,
    ומשווה את המרחק שהוא נותן בנקודה (x_px, y_px) מול מרחק אמיתי שמדדתם
    בפועל (למשל בסרט מידה). אם ההפרש גדול -- ההנחה על נוסחת הפענוח
    ב-_decode_depth_png כנראה שגויה, ויש לתקן אותה לפני שסומכים על המערכת.
    """
    depth_map = compute_metric_depth_map(image_path)
    predicted = sample_depth_at(depth_map, x_px, y_px)
    ratio = predicted / known_distance_m if known_distance_m else float("inf")
    ok = (1 - tolerance_ratio) <= ratio <= (1 + tolerance_ratio)
    print(f"נמדד ידנית: {known_distance_m}מ'  |  המודל חזה: {predicted:.2f}מ'  |  "
          f"יחס: {ratio:.2f}  |  {'תקין' if ok else 'חשד לפענוח שגוי -- בדקו את הנוסחה!'}")
    return ok