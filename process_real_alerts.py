"""
process_real_alerts.py

שולף התראות אמיתיות (2-3 תמונות עוקבות כל אחת) מ-S3. עבור כל התראה,
מוצא היכן בתמונה הייתה תזוזה בשיטה פשועה ועצמאית (הפרש פיקסלים בין
פריימים, בלי שום ניתוח של תאורה מול אובייקט -- זה לא חלק מהפרויקט הזה),
ובודק כל אזור תזוזה מול הכיול (Gemini) של המצלמה: הגיוני לאדם/רכב,
קטן מדי, או גדול מדי.

אם למצלמה עדיין אין כיול -- מכייל אותה אוטומטית (פעם אחת, עם התמונה
הראשונה של ההתראה), שומר, וממשיך.

כל התראה נשמרת לתיקייה ששמה = ההחלטה שהתקבלה:
    plausible_person_or_vehicle / too_small / too_large / no_motion_regions

הרצה:
    python process_real_alerts.py
"""

import os
import re
import random
import json
import shutil
from datetime import datetime, timedelta

import boto3
import cv2
import numpy as np

from calibrate_camera import calibrate
from classify_motion import should_send_to_yolo
from calibrate_osd_mask import ensure_osd_mask, MIN_FRAMES_FOR_CALIBRATION


def _imread_unicode(path):
    """
    כמו cv2.imread(path), אבל תומך בנתיבים עם תווים לא-אנגליים (עברית
    וכו') בווינדוס. cv2.imread/imwrite משתמשים פנימית ב-fopen של המערכת,
    שלא תומך כראוי ביוניקוד בווינדוס -- זה גורם לכישלון **שקט** (בלי
    שגיאה, סתם מחזיר None/False), לא לחריגה. כאן קוראים את הבייטים
    עצמם דרך הפונקציה הרגילה של פייתון (שכן תומכת ביוניקוד בכל
    מערכת-הפעלה), ורק אז מפענחים אותם ל-OpenCV.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except FileNotFoundError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite_unicode(path, img):
    """המקבילה-לכתיבה של _imread_unicode -- ראו שם להסבר המלא."""
    ok, encoded = cv2.imencode(".jpg", img)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(encoded.tobytes())
    return True

BUCKET = "alarem-snapshots"
REGION = "il-central-1"
SNAPSHOT_PREFIX = "snapshots/"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # תמיד תיקיית הפרויקט
                                                            # עצמה -- לא תלוי
                                                            # באיפה הטרמינל
                                                            # "היה" כשהרצנו
CALIBRATIONS_DIR = os.path.join(SCRIPT_DIR, "calibrations")
DOWNLOAD_DIR = os.path.join(SCRIPT_DIR, "alert_frames_tmp")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "alert_decisions")
SEEN_FILE = "seen_alert_batches.txt"
CAMERA_PREFIX_CACHE_FILE = "known_camera_prefixes_cache.json"
CAMERA_PREFIX_CACHE_MAX_AGE_HOURS = 24  # אחרי כמה שעות המטמון נחשב ישן ומתגלה
                                          # מחדש -- כדי שמצלמות חדשות שהתווספו
                                          # עדיין ייכנסו תוך יום, בלי לגלות
                                          # מחדש (איטי, תלוי-רשת) בכל הרצה בודדת.
NUM_BATCHES = 500

MIN_REGION_AREA = 1  # אסור למחוק רסיס תנועה לפני סיווג -- רכב רחוק
                      # יכול להיות 2–6px אחרי blur. רעש מסונן בסף-robust / OSD /
                      # classify (כבל דק וכו'), לא כאן.
DIFF_THRESHOLD = 18    # סף הפרש פיקסלים בסיסי כדי לחשוב ש"משהו זז" כאן -- רצפה,
                        # לא הסף בפועל (ראו _robust_diff_threshold): בלילה יש הרבה
                        # יותר רעש-חיישן מביום, אז רצפה קבועה אחת יוצרת עשרות/
                        # מאות כתמי-הפרש מזויפים על עלווה שמתנודדת ברוח וזוהר-אור
                        # שמשתנה קלות (ראינו בפועל -- ~150 תיבות על סצנת-לילה
                        # שבפועל כלום לא זז בה).
NOISE_ROBUST_K = 6.0   # פי-כמה מרעש-הרקע הנמדד (בפועל, בכל צמד-פריימים) נדרש
                        # הפרש כדי להיחשב תזוזה אמיתית -- ראו _robust_diff_threshold

# מעבר לילה↔יום / שינוי חשיפה קיצוני → הפרש Gradients
ILLUM_SHIFT_TRIGGER = 25.0
ROBUST_THR_ILLUM_TRIGGER = 50.0
# רכיבים קטנים מהפרש חד (בלי blur כבד) -- משחזר רכב רחוק ש-blur מוחק
SHARP_SPECK_MAX_AREA = 50


def _sobel_magnitude(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)


def _mask_keep_small_components(mask, max_area=SHARP_SPECK_MAX_AREA, min_area=1):
    """משאיר רק איים קטנים -- לרכב/אדם רחוק, בלי להציף כתמי-תאורה גדולים."""
    if not np.any(mask):
        return mask
    out = np.zeros_like(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        a = cv2.contourArea(c)
        if min_area <= a <= max_area:
            cv2.drawContours(out, [c], -1, 255, thickness=-1)
    return out


def _bbox_motion_fill(bbox, motion_mask):
    if motion_mask is None:
        return None
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = motion_mask.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return None
    return float(np.count_nonzero(motion_mask[y1:y2, x1:x2])) / area

_PULLIMG_RE = re.compile(r"^(.+_pullImg)_(\d{8}_\d{6})_(\d+)\.jpg$", re.IGNORECASE)
_ALT_RE = re.compile(r"^(.+)_(\d{8})-(\d{6})_(\d+)\.jpg$", re.IGNORECASE)


def _batch_id(name):
    m = _PULLIMG_RE.match(name)
    if m:
        return f"{m.group(1)}_{m.group(2)}", int(m.group(3))
    m = _ALT_RE.match(name)
    if m:
        return f"{m.group(1)}_{m.group(2)}_{m.group(3)}", int(m.group(4))
    return None


def _raw_camera_id(name):
    m = _PULLIMG_RE.match(name)
    if m:
        prefix = m.group(1)
        return prefix[:-len("_pullImg")] if prefix.lower().endswith("_pullimg") else prefix
    m = _ALT_RE.match(name)
    if m:
        return m.group(1)
    return None


def _normalize_camera_id(raw_camera_id):
    m = re.match(r"^(.+)_(\d+)$", raw_camera_id)
    if m:
        return f"{m.group(1)}_ch{m.group(2)}"
    return raw_camera_id


def _group_into_batches(keys):
    batches = {}
    for k in keys:
        parsed = _batch_id(os.path.basename(k))
        if not parsed:
            continue
        bid, idx = parsed
        batches.setdefault(bid, {})[idx] = k
    ordered = []
    for bid in sorted(batches.keys(), reverse=True):
        frames = batches[bid]
        paths = [frames[i] for i in sorted(frames.keys())]
        if len(paths) >= 2:
            ordered.append((bid, paths))
    return ordered


def _load_seen():
    if not os.path.isfile(SEEN_FILE):
        return set()
    with open(SEEN_FILE, encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def _save_seen(seen):
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        for bid in sorted(seen):
            f.write(bid + "\n")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name)


def _regions_from_mask(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < MIN_REGION_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, x + w, y + h))  # x1,y1,x2,y2
    return boxes


def _merge_limits_for_frame(frame_shape):
    """
    ספי מיזוג ביחס לרזולוציה -- לא קבועים בפיקסלים.

    ראינו בפועל (אתר בנייה 2560x1440): פועל מאחורי ברזל מתפצל
    לרסיסי-הפרש קטנים עם מרווחים של עשרות פיקסלים ביניהם. עם
    max_gap=15 / max_merged_dim=140 (שנקבעו לתמונות ~640) כל רסיס
    נשאר לבד, נפסל כ"קטן מדי", והפועל האמיתי נעלם. כאן מגדילים
    את הפער ואת תקרת המיזוג לפי הגודל הקצר של הפריים -- מספיק
    כדי לאחד רסיסים של אותו אדם, בלי לחזור לשרשור על כל הפריים.
    """
    h, w = frame_shape[:2]
    short = min(h, w)
    max_gap = max(20, int(0.03 * short))          # ~43px ב-1440, ~14 ב-480
    max_merged_dim = max(180, int(0.25 * short))  # ~360px ב-1440 -- סדר גודל של אדם
    return max_gap, max_merged_dim


def merge_nearby_boxes(boxes, frame_shape=None, max_gap=None, max_merged_dim=None,
                       mask=None, min_fill_ratio=0.12):
    """
    ממזג תיבות שקרובות זו לזו (פחות מ-max_gap פיקסלים ביניהן) לתיבה אחת.
    פותר בעיה אמיתית: הפרש-פיקסלים פשוט לפעמים מפצל אובייקט אמיתי אחד
    (למשל אדם מאחורי ברזל) לכמה רסיסים קטנים -- כי רק חלקים ממנו הראו
    ניגודיות מספקת מול הרקע. בלי מיזוג, כל רסיס נבדק לבד ונראה "קטן מדי",
    למרות שביחד הם בגודל הגיוני.

    אם ניתן frame_shape -- הספים מחושבים אוטומטית לפי הרזולוציה
    (_merge_limits_for_frame). אחרת משתמשים בברירות-מחדל ישנות.

    max_merged_dim -- הגנה קריטית נגד "שרשור" חמדני: בלי זה, מיזוג
    טרנזיטיבי יכול לצרף כתמי רעש מפוזרים לתיבה ענקית אחת. אם המיזוג
    היה יוצר תיבה שגובהה/רוחבה עולה על max_merged_dim -- לא ממזגים.

    mask + min_fill_ratio -- הגנה נגד באג שראינו בפועל: רסיסי-צל/עלים
    קרובים מתמזגים לתיבה בגודל-אדם עם מילוי 3–7% (רוב השטח ריק), ואז
    classify_motion רואה רק את **שטח התיבה** ושולח כ-PERSON/CAR. אם
    המילוי של האיחוד יורד מתחת לסף -- לא ממזגים, משאירים רסיסים נפרדים.

    --- עדכון (ביצועים -- זו הייתה הסיבה לתקיעה) ---
    המימוש הקודם עצר אחרי כל מיזוג יחיד והתחיל את כל הסריקה הכפולה
    (O(n²)) מחדש מאפס. עם הרבה תיבות (תמונות גדולות/סצנות רועשות) זה
    גדל הרבה יותר מהר מריבועי ותפס. כאן כל מעבר שלם על הרשימה ממזג
    כמה שיותר זוגות שהוא יכול תוך כדי, ורק בסיום המעבר בודק אם צריך
    עוד מעבר -- פי-עשרות מהיר יותר. כל בדיקות-הבטיחות (max_gap,
    max_merged_dim, min_fill_ratio) זהות לחלוטין; במקרי-שרשרת נדירים
    ממש על גבול max_merged_dim יתכן חלוקה מעט שונה של אילו תיבות
    מתקבצות יחד, אבל אף תיבה לא תפר אף כלל.
    """
    if max_gap is None or max_merged_dim is None:
        if frame_shape is not None:
            auto_gap, auto_dim = _merge_limits_for_frame(frame_shape)
            if max_gap is None:
                max_gap = auto_gap
            if max_merged_dim is None:
                max_merged_dim = auto_dim
        else:
            if max_gap is None:
                max_gap = 15
            if max_merged_dim is None:
                max_merged_dim = 140

    boxes = list(boxes)
    merged_any = True
    while merged_any:
        merged_any = False
        used = [False] * len(boxes)
        result = []
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                x1a, y1a, x2a, y2a = cur
                x1b, y1b, x2b, y2b = boxes[j]
                gap_x = max(x1a, x1b) - min(x2a, x2b)
                gap_y = max(y1a, y1b) - min(y2a, y2b)
                if gap_x <= max_gap and gap_y <= max_gap:
                    merged = (min(x1a, x1b), min(y1a, y1b), max(x2a, x2b), max(y2a, y2b))
                    merged_w = merged[2] - merged[0]
                    merged_h = merged[3] - merged[1]
                    if merged_w > max_merged_dim or merged_h > max_merged_dim:
                        continue  # המיזוג הזה היה יוצר תיבה גדולה מדי -- מדלגים על הצמד הזה
                    if mask is not None:
                        mx1, my1, mx2, my2 = merged
                        m_area = max(merged_w * merged_h, 1)
                        m_changed = int(np.count_nonzero(mask[my1:my2, mx1:mx2]))
                        need_fill = min_fill_ratio
                        if gap_x > 0 or gap_y > 0:
                            need_fill = max(min_fill_ratio, 0.20)
                        if m_changed / m_area < need_fill:
                            continue  # איחוד חלול / בליעת רסיס רחוק -- לא ממזגים
                    cur = merged
                    used[j] = True
                    merged_any = True
            result.append(cur)
        boxes = result
    return boxes


def _filter_by_motion_solidity(boxes, mask, min_solidity=0.28, erode_ksize=5,
                               min_absolute_changed_px=None):
    """
    מסנן תיבות שבהן השינוי הוא רק "שוליים דקים" (טיפוסי לצל עץ שזז
    מילימטר / נצנוץ עלים), לא גוף מוצק. אחרי שחיקה קלה של המסכה בתוך
    התיבה -- אם נשאר מעט מאוד מהפיקסלים שהשתנו, זו תנועת-קצה ולא אדם/רכב.

    חריג חשוב: מנוף/זרוע/רכב עם מבנה דק יוצרים הפרש דק אבל עם **הרבה**
    פיקסלים שהשתנו (ראינו: במת-הרמה נמחקה כי solid≈0.18 < 0.28, בזמן
    שמילוי וספירה היו גבוהים). לכן אם יש מספיק שינוי מוחלט + מילוי
    סביר + מוצקות מינימלית -- משאירים, גם מתחת ל-min_solidity המלא.
    """
    if erode_ksize < 3:
        erode_ksize = 3
    if erode_ksize % 2 == 0:
        erode_ksize += 1
    if min_absolute_changed_px is None:
        min_absolute_changed_px = max(400, int(mask.size * 0.0008))
    kernel = np.ones((erode_ksize, erode_ksize), np.uint8)
    kept = []
    for x1, y1, x2, y2 in boxes:
        sub = mask[y1:y2, x1:x2]
        area = max((x2 - x1) * (y2 - y1), 1)
        changed = int(np.count_nonzero(sub))
        if changed <= 0:
            continue
        eroded = cv2.erode(sub, kernel)
        solidity = int(np.count_nonzero(eroded)) / changed
        fill = changed / area
        if solidity >= min_solidity:
            kept.append((x1, y1, x2, y2))
            continue
        # מבנה דק אבל שינוי ממשי (מנוף/זרוע), לא שולי-צל בודדים
        if (
            changed >= min_absolute_changed_px
            and fill >= 0.12
            and solidity >= 0.12
        ):
            kept.append((x1, y1, x2, y2))
    return kept


def _expand_boxes_to_motion_extent(boxes, diff, hard_mask, hard_thresh, frame_shape):
    """
    מרחיב bbox לציור בלבד -- הסיווג רץ על זרעים קומפקטיים לפני כן.
    """
    if not boxes:
        return boxes
    h, w = frame_shape[:2]
    short = min(h, w)
    soft_thresh = max(DIFF_THRESHOLD * 0.7, hard_thresh * 0.7)
    _, soft = cv2.threshold(diff, soft_thresh, 255, cv2.THRESH_BINARY)
    soft = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    pad = max(4, int(0.01 * short))
    min_core_area = max(150, int(short * 0.12))  # מתחת לזה -- רק ריפוד

    expanded = []
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        core_area = bw * bh
        if core_area < min_core_area:
            expanded.append((
                max(0, x1 - pad), max(0, y1 - pad),
                min(w, x2 + pad), min(h, y2 + pad),
            ))
            continue

        # הרחבה יחסית לגודל הליבה, עם תקרה לפי רזולוציה
        max_expand = max(12, min(int(0.06 * short), int(1.15 * max(bw, bh))))
        X1 = max(0, x1 - max_expand)
        Y1 = max(0, y1 - max_expand)
        X2 = min(w, x2 + max_expand)
        Y2 = min(h, y2 + max_expand)
        hard_roi = hard_mask[Y1:Y2, X1:X2]
        soft_roi = soft[Y1:Y2, X1:X2]
        if not np.any(hard_roi):
            expanded.append((x1, y1, x2, y2))
            continue
        grow_k = max_expand if max_expand % 2 == 1 else max_expand + 1
        allowed = cv2.dilate(hard_roi, np.ones((grow_k, grow_k), np.uint8))
        combined = cv2.bitwise_or(cv2.bitwise_and(soft_roi, allowed), hard_roi)
        ys, xs = np.where(combined > 0)
        if len(xs) == 0:
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        else:
            nx1 = int(xs.min()) + X1
            ny1 = int(ys.min()) + Y1
            nx2 = int(xs.max()) + X1 + 1
            ny2 = int(ys.max()) + Y1 + 1
        # לא לתת לתיבה לגדול יותר מ-~2.5x בכל צד ביחס לליבה
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        max_w, max_h = bw * 2.5, bh * 2.5
        if (nx2 - nx1) > max_w:
            nx1 = int(max(X1, cx - max_w / 2))
            nx2 = int(min(X2, cx + max_w / 2))
        if (ny2 - ny1) > max_h:
            ny1 = int(max(Y1, cy - max_h / 2))
            ny2 = int(min(Y2, cy + max_h / 2))
        nx1 = max(0, nx1 - pad)
        ny1 = max(0, ny1 - pad)
        nx2 = min(w, nx2 + pad)
        ny2 = min(h, ny2 + pad)
        expanded.append((nx1, ny1, nx2, ny2))
    return expanded


def _filter_by_fill_ratio(boxes, mask, min_fill_ratio=0.12, min_absolute_changed_px=None):
    """
    מסנן תיבות לפי "יחס מילוי" -- כמה אחוז מהתיבה בפועל מכיל פיקסלים
    שהשתנו (מתוך המסכה עצמה), לא רק גודל התיבה. אובייקט מוצק (אדם/רכב)
    שזז ממלא את רוב התיבה שלו. חוט/מוט/כבל שמרטט יוצר תיבה שהיא איחוד
    בין המיקום הישן לחדש -- אבל בפועל רק פס דק בתוכה השתנה, אז יחס
    המילוי שלו נמוך מאוד. זה עקרוני (לא ספציפי לחוט אחד), אז תופס גם
    וריאציות עתידיות דומות בלי לרדוף כל מקרה בנפרד.

    min_absolute_changed_px -- רשת ביטחון: אם כבר השתנו הרבה מספיק
    פיקסלים בפועל (במספר מוחלט, לא באחוז), לא בודקים אחוז בכלל. זה נועד
    למקרה שבו אובייקט אמיתי (למשל אדם) נקלע במקרה לאותה תיבה כמו משהו
    לא-קשור ודק (חוט/כבל), בגלל MORPH_CLOSE שמחבר ביניהם -- ואז אחוז
    המילוי הכולל של התיבה נמוך גם אם האובייקט האמיתי עצמו השאיר הרבה
    פיקסלים שהשתנו. ברירת-המחדל נמתחת עם שטח הפריים -- סף קבוע 1500
    היה מדי נמוך ב-2560x1440 ושיחרר תיבות-ענק חלולות (מילוי ~5%).
    """
    if min_absolute_changed_px is None:
        # ~0.08% משטח הפריים, רצפה 400 (תמונות קטנות)
        min_absolute_changed_px = max(400, int(mask.size * 0.0008))

    # תיבה שגדולה מחלק ניכר מהפריים לא זכאית ל"רשת ביטחון" של ספירה
    # מוחלטת -- אחרת רעש-תאורה מפוזר אחרי CLOSE הופך לתיבות-ענק חלולות
    # (מילוי ~5%) שעוברות רק כי נספרו אלפי פיקסלים רעש.
    # 1.5% מהפריים ≈ 55k px² ב-2560x1440 -- מעל זה רק יחס-מילוי מלא.
    large_box_area = int(mask.size * 0.015)

    kept = []
    for x1, y1, x2, y2 in boxes:
        area = max((x2 - x1) * (y2 - y1), 1)
        changed_pixels = int(np.count_nonzero(mask[y1:y2, x1:x2]))
        fill_ratio = changed_pixels / area
        if fill_ratio >= min_fill_ratio:
            kept.append((x1, y1, x2, y2))
            continue
        if (
            area <= large_box_area
            and changed_pixels >= min_absolute_changed_px
            and fill_ratio >= 0.05
        ):
            kept.append((x1, y1, x2, y2))
    return kept


# ---------------------------------------------------------------------------
# זיהוי דינמי של כיתוב שרוף (OSD) -- חותמת זמן / שם מצלמה.
#
# שתי קוטביות נפוצות:
#   א. טקסט בהיר על רקע כהה (לבן/צהוב שרוף) -- הרוב.
#   ב. טקסט כהה על רקע בהיר/שרוף-שמש -- ראינו PERSON/CAR על ספרת-שניות
#      כשהמסכה חיפשה רק דיו בהיר והספרה הייתה אפורה-כהה על לבן.
# ---------------------------------------------------------------------------
OSD_BRIGHT_THRESHOLD = 170
OSD_DARK_THRESHOLD = 120
OSD_MAX_TEXT_H_FRAC = 0.06
OSD_MIN_TEXT_H_PX = 2            # אחרי blur ספרת-שניות יכולה להיות 2–3px
OSD_MIN_ASPECT = 2.0
OSD_MIN_INK_FILL = 0.12
OSD_TIMESTAMP_CHARS = 22          # לא בשימוש יותר לתקרת-מחיקה (ראו
                                    # OSD_MAX_ERASURE_CHARS) -- נשאר כתיעוד
OSD_MAX_ERASURE_CHARS = 6          # תקרת-בטיחות **קטנה בהרבה** לגדילת-הרצף
                                    # שנמחק. 22 תווים איפשר לטקסטורה צפופה
                                    # (עלווה, חשכת-לילה) "לגדול" למאות פיקסלים
                                    # כי כמעט תמיד יש עוד פיקסל-כהה בטווח --
                                    # ראינו את זה גם בלילה וגם ביום ליד עצים.
                                    # חותמת-זמן אמיתית לא צריכה יותר מכמה
                                    # תווים ברצף כדי שהניקוי יתפוס אותה.
OSD_SUPPORT_MIN_CHARS = 6
OSD_TOP_BAND_FRAC = 0.14         # רק פס עליון -- לא מוחקים אנשים כהים באמצע
OSD_DARK_POLARITY_MIN_BG_BRIGHTNESS = 140  # בדיקת-כהה רק כשהרקע עצמו בהיר
                                             # מספיק (שמש) שדיו-כהה עליו בכלל
                                             # הגיוני -- בלילה כמעט הכל כהה,
                                             # אז הבדיקה חסרת-משמעות ומוחקת
                                             # תנועה אמיתית (ראו רכב-לילה שנמחק)
DIFF_BLUR_KSIZE = 3              # 5 מחק קצוות של רכב רחוק; 3 מאזן רעש/רגישות


def _osd_has_timestamp_support(ink, x, y, bw, bh, frame_w, frame_h):
    """
    דורש תו-כיתוב **צמוד** (שמאל או ימין, במרווח סביר של עד ~1.5 רוחב-תו) --
    לא רק 'אותו גובה' באיזשהו מקום רחוק בתמונה. זה מתקן באג אמיתי: כתם
    תנועה מבודד (למשל רכב רחוק בכביש) שבמקרה חלק את אותו קו-גובה עם
    חותמת-זמן רחוקה נמחק בטעות, כי הבדיקה הישנה סרקה חלון רחב (~176px)
    בלי לבדוק *היכן* בתוכו נמצא הדיו. כיתוב אמיתי (ספרות/אותיות ברצף)
    תמיד יהיה לו שכן צמוד; כתם בודד -- לא.
    """
    char_w = max(bh // 2, 4)
    adjacency_gap = int(char_w * 1.5)  # מרווח סביר בין תווים סמוכים באותה חותמת
    y1 = max(0, y)
    y2 = min(frame_h, y + bh)
    if y2 <= y1:
        return False

    min_hits = max(2, bh // 4)

    def _has_neighbor(xa, xb):
        if xb <= xa:
            return False
        strip = ink[y1:y2, xa:xb]
        col_hits = np.count_nonzero(strip, axis=0)
        return bool(np.any(col_hits >= min_hits))

    has_left = _has_neighbor(max(0, x - adjacency_gap), x)
    has_right = _has_neighbor(x + bw, min(frame_w, x + bw + adjacency_gap))
    return has_left or has_right


def _osd_ink_fill(gray_a, gray_b, x, y, bw, bh, polarity):
    """שיעור פיקסלי-דיו בתיבה לפי קוטביות ('bright' / 'dark')."""
    roi = np.minimum(gray_a[y:y + bh, x:x + bw], gray_b[y:y + bh, x:x + bw]) if polarity == "dark" \
        else np.maximum(gray_a[y:y + bh, x:x + bw], gray_b[y:y + bh, x:x + bw])
    if polarity == "bright":
        ink_px = roi >= OSD_BRIGHT_THRESHOLD
    else:
        ink_px = roi <= OSD_DARK_THRESHOLD
    return float(ink_px.mean()) if roi.size else 0.0


def _measure_ink_run_extent(ink, x, y, bw, bh, frame_w, adjacency_gap, max_total_width):
    """
    מודד את הטווח **האמיתי** של רצף-דיו רציף (לא חלון קבוע) -- מתחילים
    מגבולות הכתם שכבר זוהה, ומרחיבים שמאלה/ימינה כל עוד יש דיו בתוך
    adjacency_gap פיקסלים (כמו ב-_osd_has_timestamp_support), עוצרים
    ברגע שיש פער אמיתי. זה מה שגורם למחיקת-OSD לכסות רק את השורה
    שבאמת מכילה כיתוב רציף, לא אזור-ענק (220px) שבמקרה חולק גובה עם
    כיתוב אמיתי במקום אחר בפריים.
    """
    y1, y2 = max(0, y), y + bh
    min_hits = max(2, bh // 4)

    def _col_has_ink(col):
        if col < 0 or col >= frame_w:
            return False
        return bool(np.count_nonzero(ink[y1:y2, col]) >= min_hits)

    left = x
    gap = 0
    while gap < adjacency_gap and (x - left) < max_total_width:
        left -= 1
        if left < 0:
            left = 0
            break
        if _col_has_ink(left):
            gap = 0
        else:
            gap += 1
    left = min(left + gap, x)  # חוזרים לאחור על פני הפער הסופי שלא היה בו דיו

    right = x + bw
    gap = 0
    while gap < adjacency_gap and (right - (x + bw)) < max_total_width:
        if right >= frame_w:
            break
        if _col_has_ink(right):
            gap = 0
        else:
            gap += 1
        right += 1
    right = max(right - gap, x + bw)

    return left, right


def _mask_osd_for_polarity(mask, g1, g2, ink, polarity):
    """מוצא ומאפס חותמת בקוטביות אחת -- מוגבל לפס העליון."""
    h, w = mask.shape
    top_y = max(12, int(h * OSD_TOP_BAND_FRAC))
    max_text_h = max(int(h * OSD_MAX_TEXT_H_FRAC), 16)
    clear = np.zeros((h, w), dtype=np.uint8)

    band = np.zeros_like(mask)
    band[:top_y, :] = mask[:top_y, :]
    candidates = cv2.bitwise_and(band, ink)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, np.ones((3, 21), np.uint8))
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return clear

    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if y >= top_y:
            continue
        if bh < OSD_MIN_TEXT_H_PX or bh > max_text_h:
            continue
        min_area = 4 if bh <= 4 else 8
        if cv2.contourArea(c) < min_area:
            continue
        if _osd_ink_fill(g1, g2, x, y, bw, bh, polarity) < OSD_MIN_INK_FILL:
            continue

        wide_text = bw >= bh * OSD_MIN_ASPECT
        single_digit = (
            not wide_text
            and bw <= max(bh * 1.4, 18)
            and _osd_has_timestamp_support(ink, x, y, bw, bh, w, h)
        )
        short_digit_run = (
            bh <= 5
            and 4 <= bw <= 28
            and _osd_has_timestamp_support(ink, x, y, bw, max(bh, 4), w, h)
        )
        if not wide_text and not single_digit and not short_digit_run:
            continue

        char_w = max(bh // 2, 4)
        adjacency_gap = int(char_w * 1.5)
        max_total_width = char_w * OSD_MAX_ERASURE_CHARS  # תקרת-בטיחות קטנה, ראו הערה למעלה
        pad_y = max(2, bh // 4)
        x1, x2 = _measure_ink_run_extent(ink, x, y, bw, bh, w, adjacency_gap, max_total_width)
        y1 = max(0, y - pad_y)
        y2 = min(top_y, y + bh + pad_y)
        window = cv2.bitwise_and(mask[y1:y2, x1:x2], ink[y1:y2, x1:x2])
        clear[y1:y2, x1:x2] = cv2.bitwise_or(clear[y1:y2, x1:x2], window)

    return clear


def _mask_osd_dynamic(mask, gray_first, gray_last):
    """
    חותמת-זמן בפס העליון בלבד (בהיר+כהה).

    בדיקת-הקוטביות-הכהה (טקסט כהה) הגיונית **רק** על רקע בהיר-מהשמש
    (ראו התיעוד המקורי) -- בלילה כמעט כל הפריים כבר "כהה" מתחת לסף,
    מה שהופך את הבדיקה חסרת-משמעות (הכל "דיו"). מדלגים עליה כשהרקע
    בפס העליון עצמו לא בהיר מספיק -- זו הייתה הסיבה שרכב אמיתי בלילה
    (28x20px, ליד רכב אחר שכבר זוהה נכון) נמחק בטעות כ"כיתוב".
    """
    g1 = gray_first.astype(np.uint8)
    g2 = gray_last.astype(np.uint8)
    bright_ink = ((g1 >= OSD_BRIGHT_THRESHOLD) | (g2 >= OSD_BRIGHT_THRESHOLD)).astype(np.uint8) * 255

    top_y = max(12, int(mask.shape[0] * OSD_TOP_BAND_FRAC))
    top_band_mean = float(np.mean(g1[:top_y, :]))
    clear = _mask_osd_for_polarity(mask, g1, g2, bright_ink, "bright")
    if top_band_mean >= OSD_DARK_POLARITY_MIN_BG_BRIGHTNESS:
        dark_ink = ((g1 <= OSD_DARK_THRESHOLD) | (g2 <= OSD_DARK_THRESHOLD)).astype(np.uint8) * 255
        clear = cv2.bitwise_or(clear, _mask_osd_for_polarity(mask, g1, g2, dark_ink, "dark"))
    if not np.any(clear):
        return mask

    clear = cv2.dilate(clear, np.ones((5, 7), np.uint8))
    h = mask.shape[0]
    top_limit = max(12, int(h * OSD_TOP_BAND_FRAC)) + 8
    clear[top_limit:, :] = 0
    mask = mask.copy()
    mask[clear > 0] = 0
    return mask


def _clean_motion_mask(mask):
    """
    ניקוי מסכת-הפרש אחרי סף+OSD.

    שלב 1 -- OPEN קטן (3x3): מוחק רעש-נקודתי-מבודד (בעיקר רעש-דחיסת-JPEG,
    שמתרכז לאורך קווי-ניגודיות-גבוהה כמו פוגות-אריחים/קצוות-חדים -- ראינו
    בפועל: זוג-פריימים זהה-לחלוטין לעין ייצר עדיין 39,418 פיקסלים "שהשתנו"
    לפי הסף, שהתבררו כרעש-דחיסה, לא תנועה). נבדק ואומת (סינתטית) ששריד-
    תנועה-אמיתי ברוחב 3+ פיקסלים שורד את זה ב-100% -- רק רסיסים דקים-מ-2
    פיקסלים נמחקים, שזה כבר מתחת לרזולוציה-שמישהו-יכול-לזהות-ממילא.

    שלב 2 -- CLOSE (5x5, כמו קודם): מחבר רסיסים קרובים של אותו אובייקט
    **אחרי** שהרעש-המבודד כבר נוקה. בלי השלב-הזה-קודם, ראינו בפועל: CLOSE
    לבד לא רק "לא-מנקה" רעש-דחיסה -- הוא **מגדיל** אותו (מחבר נקודות-רעש-
    סמוכות לכתמים-גדולים-מספיק כדי לעבור סינון-גודל ולהישלח בטעות).
    """
    open_kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    close_kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)


def _robust_diff_threshold(diff, floor=DIFF_THRESHOLD, k=NOISE_ROBUST_K):
    """
    סף-הפרש **מסתגל לרעש בפועל** של הצמד-פריימים הזה, במקום קבוע גורף
    לכל תנאי-תאורה. ברוב הפריים (שבו באמת כלום לא זז) ההפרש אמור להיות
    קרוב ל-0 -- אבל בלילה, עם gain/ISO גבוה של המצלמה, רעש-חיישן טבעי
    מרים את כל הרצפה הזו. אם משתמשים בסף-קבוע (18) שנקבע לפי תנאי-יום,
    הרעש הזה עצמו נחצה ומזוהה כ"תזוזה" -- בדיוק מה שראינו בפועל
    (עלווה שמתנודדת ברוח + זוהר-אור ~150 תיבות מזויפות, בסצנת-לילה
    שכלום לא זז בה בפועל).

    שיטה: median + k*MAD (סטיית-חתך חסינה, לא ממוצע/סטיית-תקן רגילים
    שרגישים לזנב הכבד של פיקסלים שבאמת השתנו) -- מודדים כמה "רועש"
    הצמד הזה בפועל, ודורשים הפרש גדול משמעותית מהרעש הזה. בסצנת-יום
    שקטה median~0 ו-MAD~0, אז הסף חוזר לרצפה (floor) הרגילה -- לא
    פוגעים ברגישות היום. בלילה רועש הסף עולה אוטומטית.
    """
    diff_f = diff.astype(np.float32)
    median = float(np.median(diff_f))
    mad = float(np.median(np.abs(diff_f - median)))
    robust_std = 1.4826 * mad  # הגורם הסטנדרטי שהופך MAD ל"סטיית-תקן שקולה"
    return max(floor, median + k * robust_std)


LARGE_BOX_FRAME_FRAC = 0.35   # אותו סף כמו FRAME_AREA_BIGGER_FRAC ב-classify_motion.py --
                               # תיבה מעל זה מנסים "לחלץ" ממנה גרעין-מוצק לפני שמוותרים
MIN_CORE_AREA_PX = 200         # גרעין ששרד שחיקה אבל קטן-מדי מזה -- כנראה לא-כלום, מתעלמים


def _extract_solid_core(mask, bbox, short_dim):
    """
    מקבלת תיבה-ענקית (מעל LARGE_BOX_FRAME_FRAC מהפריים) ומנסה "לחלץ"
    ממנה תת-אזור קומפקטי-ומוצק -- למשל צללית-אדם שנקלעה לתוך שינוי-
    תאורה-כללי-ומחובר-פיזית (אותו contour, כי הפיקסלים-שהשתנו יוצרים
    רצף אחד). שחיקה (erode) בקרנל יחסי-לרזולוציה: אזור-דליל/מפוזר
    (שינוי-תאורה) כמעט נעלם משחיקה; גרעין-מוצק-ורציף (אדם) שורד ברובו.

    מחזירה bbox חדש וקטן (רק סביב הגרעין ששרד, עם ריפוד-חזרה לפצות על
    השחיקה) -- או None אם שום דבר לא שרד בגודל משמעותי (סימן שזה באמת
    היה דליל/מפוזר לכל אורכו, לא מסתיר גרעין-אמיתי).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    sub = mask[y1:y2, x1:x2]
    if sub.size == 0:
        return None

    k = max(9, int(short_dim * 0.03))
    if k % 2 == 0:
        k += 1
    eroded = cv2.erode(sub, np.ones((k, k), np.uint8))

    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CORE_AREA_PX:
        return None

    cx, cy, cw, ch = cv2.boundingRect(largest)
    # מרפדים בחזרה בכמות-השחיקה (k), כדי לפצות על מה שהשחיקה "אכלה" מהקצוות
    core_x1 = x1 + max(0, cx - k)
    core_y1 = y1 + max(0, cy - k)
    core_x2 = x1 + min(sub.shape[1], cx + cw + k)
    core_y2 = y1 + min(sub.shape[0], cy + ch + k)
    return (core_x1, core_y1, core_x2, core_y2)


def _replace_oversized_boxes_with_cores(boxes, mask, frame_shape):
    """
    עוברת על התיבות הסופיות; כל תיבה מעל LARGE_BOX_FRAME_FRAC מהפריים
    מקבלת ניסיון-חילוץ-גרעין-מוצק (ראו _extract_solid_core). אם נמצא
    גרעין -- **מחליפים** את התיבה-הענקית בגרעין-הקטן, כדי ש-classify_motion
    יבדוק אותו מול הגודל-הצפוי **במיקום-שלו-בלבד**, לא מול כל הפריים.
    אם לא נמצא גרעין (זה באמת דליל/מפוזר-לכל-אורכו) -- משאירים את
    התיבה-הענקית כמו שהיא (עדיין תסווג BIGGER כרגיל, נכון).
    """
    h, w = frame_shape[:2]
    frame_area = h * w
    short_dim = min(h, w)
    result = []
    for bbox in boxes:
        x1, y1, x2, y2 = bbox
        area = abs(x2 - x1) * abs(y2 - y1)
        if frame_area and area > frame_area * LARGE_BOX_FRAME_FRAC:
            core = _extract_solid_core(mask, bbox, short_dim)
            result.append(core if core is not None else bbox)
        else:
            result.append(bbox)
    return result


def find_motion_regions(frames, static_osd_mask=None):
    """
    זיהוי תזוזה. מדיניות recall-first: כל תזוזה ששרדה סף+OSD מגיעה לסיווג
    -- בלי מחיקת רסיסים קטנים (רכב רחוק).

    מסלולים: raw / brightness-norm / (בשינוי תאורה קיצוני) gradients.
    בנוסף: איים קטנים מהפרש חד (בלי blur כבד) מאוחדים למסכה.

    static_osd_mask: מסכה קבועה (מ-calibrate_osd_mask.py) של מיקום
    חותמת-הזמן **הספציפי** למצלמה הזו -- כשקיימת, משתמשים בה **במקום**
    היוריסטיקת-הצורה (_mask_osd_dynamic), כי ראינו בפועל שההיוריסטיקה
    מוחקת בטעות תנועה אמיתית (עצים, רכב-לילה) שבמקרה "נראית" כמו ספרה.
    """
    gray_first = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray_last = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY)
    if gray_first.shape != gray_last.shape:
        gray_last = cv2.resize(gray_last, (gray_first.shape[1], gray_first.shape[0]))

    k = DIFF_BLUR_KSIZE | 1
    blur_first = cv2.GaussianBlur(gray_first, (k, k), 0)
    blur_last = cv2.GaussianBlur(gray_last, (k, k), 0)
    sharp_diff = cv2.absdiff(gray_first, gray_last)

    def _boxes_from_diff(diff_img):
        thresh = _robust_diff_threshold(diff_img)
        _, motion_mask = cv2.threshold(diff_img, thresh, 255, cv2.THRESH_BINARY)
        # רכב רחוק: blur מחליש קצוות -- מוסיפים איים קטנים מהפרש החד
        _, sharp_mask = cv2.threshold(sharp_diff, thresh, 255, cv2.THRESH_BINARY)
        sharp_small = _mask_keep_small_components(sharp_mask)
        motion_mask = cv2.bitwise_or(motion_mask, sharp_small)
        if static_osd_mask is not None and static_osd_mask.shape == motion_mask.shape:
            motion_mask = motion_mask.copy()
            motion_mask[static_osd_mask > 0] = 0
        else:
            if static_osd_mask is not None:
                # מסכה קיימת בדיסק אבל בגודל-לא-תואם לפריים הנוכחי -- ראינו
                # בפועל קריסה (IndexError) כשמצלמה החליפה רזולוציה, או שהמסכה
                # נבנתה בטעות מתמונות של רזולוציה אחרת. לא סומכים עליה במקרה
                # כזה -- נופלים להיוריסטיקה הישנה במקום לקרוס.
                print(f"  [!] אזהרה: מסכת-OSD שמורה בגודל {static_osd_mask.shape} "
                      f"לא תואמת לפריים הנוכחי {motion_mask.shape} -- מתעלמים ממנה, "
                      f"משתמשים בהיוריסטיקה הישנה.")
            motion_mask = _mask_osd_dynamic(motion_mask, gray_first, gray_last)
        motion_mask = _clean_motion_mask(motion_mask)
        boxes = merge_nearby_boxes(
            _regions_from_mask(motion_mask),
            frame_shape=gray_first.shape,
            mask=motion_mask,
        )
        return boxes, motion_mask, diff_img, thresh

    raw_diff = cv2.absdiff(blur_first, blur_last)
    raw_boxes, raw_mask, raw_diff_kept, raw_thr = _boxes_from_diff(raw_diff)

    brightness_shift = float(np.mean(blur_last.astype(np.float32)) - np.mean(blur_first.astype(np.float32)))
    blur_last_adjusted = np.clip(blur_last.astype(np.float32) - brightness_shift, 0, 255).astype(np.uint8)
    norm_diff = cv2.absdiff(blur_first, blur_last_adjusted)
    norm_boxes, norm_mask, norm_diff_kept, norm_thr = _boxes_from_diff(norm_diff)

    extreme_illum = (
        abs(brightness_shift) > ILLUM_SHIFT_TRIGGER
        or norm_thr > ROBUST_THR_ILLUM_TRIGGER
        or raw_thr > ROBUST_THR_ILLUM_TRIGGER
    )
    if extreme_illum:
        grad_diff = cv2.absdiff(_sobel_magnitude(blur_first), _sobel_magnitude(blur_last))
        grad_boxes, grad_mask, grad_diff_kept, grad_thr = _boxes_from_diff(grad_diff)
        if np.any(grad_mask):
            grad_mask = cv2.dilate(grad_mask, np.ones((5, 5), np.uint8))
            grad_mask = _clean_motion_mask(grad_mask)
            grad_boxes = merge_nearby_boxes(
                _regions_from_mask(grad_mask),
                frame_shape=gray_first.shape,
                mask=grad_mask,
            )
        if grad_boxes:
            chosen_boxes, chosen_mask = grad_boxes, grad_mask
            chosen_diff, chosen_thr = grad_diff_kept, grad_thr
        elif norm_boxes:
            chosen_boxes, chosen_mask = norm_boxes, norm_mask
            chosen_diff, chosen_thr = norm_diff_kept, norm_thr
        else:
            chosen_boxes, chosen_mask = raw_boxes, raw_mask
            chosen_diff, chosen_thr = raw_diff_kept, raw_thr
    elif norm_boxes:
        chosen_boxes, chosen_mask = norm_boxes, norm_mask
        chosen_diff, chosen_thr = norm_diff_kept, norm_thr
    else:
        chosen_boxes, chosen_mask = raw_boxes, raw_mask
        chosen_diff, chosen_thr = raw_diff_kept, raw_thr

    chosen_boxes = _replace_oversized_boxes_with_cores(chosen_boxes, chosen_mask, gray_first.shape)

    global_coverage = float(np.count_nonzero(chosen_mask)) / chosen_mask.size
    return chosen_boxes, global_coverage, chosen_mask, chosen_diff, chosen_thr


CALIBRATION_FAILURE_COOLDOWN_HOURS = 6


def _gather_frame_pool_for_osd(raw_camera_id, max_frames=6):
    """
    אוספת עד max_frames תמונות "0.jpg" מתיקיות-התראות **קיימות כבר בדיסק**
    (מ-alert_frames_tmp) עבור אותה מצלמה -- כל תיקייה כזו כבר מייצגת
    התראה מזמן-אמת שונה (חותמת-הזמן בשם התיקייה). זה בדיוק "כמה תמונות
    רחוקות בזמן" שדרושות לכיול ה-OSD, בלי צורך להוריד שום דבר נוסף --
    זה כבר קיים אצלנו מריצות/התראות קודמות באותה ריצה.
    """
    if not os.path.isdir(DOWNLOAD_DIR):
        return []
    safe_cam = _safe(raw_camera_id)
    found = []
    for name in os.listdir(DOWNLOAD_DIR):
        if safe_cam not in name:
            continue
        candidate = os.path.join(DOWNLOAD_DIR, name, "0.jpg")
        if os.path.isfile(candidate):
            found.append(candidate)
        if len(found) >= max_frames:
            break
    return found


def _ensure_calibration(camera_id, candidate_frame_paths):
    """
    אם אין עדיין כיול למצלמה הזו -- מכייל אותה עכשיו, מנסה את כל התמונות
    שיש מההתראה הנוכחית (2-3) עד שנמצאת אחת עם עוגן אמין.

    אם הכיול נכשל -- שומרים סימון "נכשל, עם חותמת זמן", כדי שלא ננסה
    שוב על כל התראה חדשה מאותה מצלמה (בזבוז זמן/כסף על מצלמה שקשה
    לכייל) -- רק אחרי כמה שעות (CALIBRATION_FAILURE_COOLDOWN_HOURS).
    """
    camera_dir = os.path.join(CALIBRATIONS_DIR, camera_id)
    json_path = os.path.join(camera_dir, "calibration.json")
    if os.path.exists(json_path):
        return json_path

    failed_marker = os.path.join(camera_dir, "calibration_failed.json")
    if os.path.exists(failed_marker):
        with open(failed_marker, encoding="utf-8") as f:
            failed_info = json.load(f)
        failed_at = datetime.fromisoformat(failed_info["failed_at"])
        hours_since = (datetime.utcnow() - failed_at).total_seconds() / 3600
        if hours_since < CALIBRATION_FAILURE_COOLDOWN_HOURS:
            print(f"  [{camera_id}] כיול נכשל לאחרונה ({hours_since:.1f} שעות -- "
                  f"מדלג עד {CALIBRATION_FAILURE_COOLDOWN_HOURS} שעות), לא מנסה שוב עכשיו.")
            return json_path
        print(f"  [{camera_id}] כישלון כיול קודם ישן ({hours_since:.1f} שעות) -- מנסה שוב.")

    print(f"  [{camera_id}] אין כיול קיים -- מכייל עכשיו...")
    result = calibrate(candidate_frame_paths, camera_id)

    if result is None:
        os.makedirs(camera_dir, exist_ok=True)
        with open(failed_marker, "w", encoding="utf-8") as f:
            json.dump({"failed_at": datetime.utcnow().isoformat()}, f)
    elif os.path.exists(failed_marker):
        os.remove(failed_marker)  # הצליח -- מנקים סימון כישלון ישן אם היה

    return json_path


GLOBAL_DISTURBANCE_THRESHOLD = 0.25  # אם יותר מ-25% מהפריים השתנה, זו כנראה
                                      # הפרעה כללית בסצנה (ערפל/רעש/תאורה),
                                      # לא אירוע מקומי -- מסמנים את כל התיבות
                                      # מההתראה הזו כ"פחות אמינות", לא מתעלמים.
MANY_REGIONS_DISTURBANCE_THRESHOLD = 25  # רשת ביטחון נוספת: ראינו בפועל סצנת-
                                           # לילה עם רק 8.6% שטח-כולל שהשתנה
                                           # (מתחת לסף האחוזים למעלה) אבל
                                           # **~150 תיבות תזוזה נפרדות** --
                                           # עלווה שמתנודדת ברוח יוצרת רעש
                                           # *מפוזר* (הרבה כתמים קטנים), לא
                                           # כתם-ענק אחד, אז אחוז-השטח-הכולל
                                           # מפספס את זה. מספר גדול של אזורים
                                           # נפרדים הוא סימן חסין-יותר להפרעה
                                           # מפוזרת (רוח/רעש), לא כמה אובייקטים
                                           # בודדים שזזו בפועל.


def _label_for_verdict(send, reason, high_disturbance=False):
    if send:
        return "PERSON/CAR (disturbed scene)" if high_disturbance else "PERSON/CAR"
    if "גדול מדי" in reason:
        return "BIGGER"
    return "SMALLER"


# כשיש רק כמה תיבות SMALLER בפריים, כל אחת מהן שווה הצגה -- אין "עומס"
# שצריך לנקות. הסינון הבא מתעורר **רק** כשבאמת יש עשרות (סצנת-רעש/
# הפרעה), ואז מציג רק את ה-N הכי-משמעותיות (לפי יחס בפועל/צפוי, לא
# לפי גודל-פיקסלים מוחלט -- כדי לא לפגוע בתיבות-רחוקות-קטנות-אמיתיות).
# תיבות שאין להן יחס-ניתן-לחישוב (למשל דחיית "צורה קיצונית-דקה") תמיד
# מוצגות, לא נכנסות לספירה/לדירוג הזה כלל.
SMALLER_DECLUTTER_COUNT_THRESHOLD = 20  # "עשרות" -- מתחת לזה, מציגים הכל
SMALLER_DECLUTTER_KEEP_TOP_N = 10
_SIZE_RATIO_RE = re.compile(r"צפוי[\u2265>=]+(\d+(?:\.\d+)?)px\u00b2.*?בפועל\s*(\d+(?:\.\d+)?)px\u00b2")


def _smaller_box_significance_ratio(reason):
    """
    שולף מתוך מחרוזת-הנימוק (אותה שכבר נכתבת ל-info.json, לא ממציאים
    שדה חדש) את הצפוי/בפועל, ומחזיר את היחס. אם הנימוק לא בפורמט הזה
    (למשל 'צורה קיצונית-דקה' -- דחיית-כבל/מוט, שאין לה את שני המספרים
    האלה) -- מחזיר None; תיבות כאלה תמיד מוצגות, לא נכנסות לדירוג.
    """
    m = _SIZE_RATIO_RE.search(reason)
    if not m:
        return None
    stated_min, blob_area = float(m.group(1)), float(m.group(2))
    if stated_min <= 0:
        return None
    return blob_area / stated_min


def _smaller_box_absolute_area(reason):
    """
    שולף מתוך אותה מחרוזת-נימוק את ה-blob_area **הגולמי** (בלי לחלק
    בצפוי-לאדם/רכב). ראו SMALLER_FOLDER_MIN_VISIBLE_AREA_FRAC למטה להסבר
    למה זה, ולא היחס, הוא הקריטריון הנכון ל"האם זה ניכר-לעין".
    מחזיר None אם הנימוק לא בפורמט הזה (למשל 'צורה קיצונית-דקה').
    """
    m = _SIZE_RATIO_RE.search(reason)
    if not m:
        return None
    return float(m.group(2))


def draw_annotated_image(frame, motion_boxes, region_verdicts, high_disturbance=False):
    """
    מצייר על עותק של הפריים את כל תיבות התנועה, עם צבע ותווית לפי
    הסיווג (PERSON/CAR ירוק, BIGGER אדום, SMALLER כתום) -- כדי שאפשר
    יהיה לבדוק בעין אם הזיהוי נכון, בלי לפתוח את info.json בכל פעם.

    אם high_disturbance=True (אחוז גדול מהפריים השתנה בכללי -- ערפל/רעש/
    תאורה, לא אירוע מקומי) -- תיבות PERSON/CAR מסומנות בצהוב, לא ירוק,
    כדי לאותת "זה נשלח ליולו כמו תמיד (recall-first), אבל תבדקו ביתר
    זהירות -- זה קרה בסצנה מוטרדת, לא רגועה".

    תיבות SMALLER: אם יש פחות מ-SMALLER_DECLUTTER_COUNT_THRESHOLD כאלה
    בפריים -- כולן מצוירות, בלי שום סינון. אם יש **עשרות** (מעל הסף) --
    מציגים רק את SMALLER_DECLUTTER_KEEP_TOP_N (10) המשמעותיות ביותר,
    לפי יחס בפועל/צפוי (לא גודל-פיקסלים מוחלט, כדי לא לפגוע בתיבה-קטנה-
    אמיתית-במרחק-רחוק). זה משפיע רק על מה שמצויר -- ה-info.json/הסיווג/
    מה-שנשלח-ליולו לא משתנים בכלל.
    """
    img = frame.copy()
    colors = {"PERSON/CAR": (0, 200, 0), "PERSON/CAR (disturbed scene)": (0, 220, 255),
              "BIGGER": (0, 0, 230), "SMALLER": (0, 150, 255)}

    labeled = [
        (bbox, _label_for_verdict(send, reason, high_disturbance), reason)
        for bbox, (send, reason) in zip(motion_boxes, region_verdicts)
    ]

    smaller_items = [(bbox, reason) for bbox, label, reason in labeled if label == "SMALLER"]
    skip_ids = set()
    if len(smaller_items) > SMALLER_DECLUTTER_COUNT_THRESHOLD:
        # תיבות-בלי-יחס-ניתן-לחישוב (למשל "צורה קיצונית-דקה") מקבלות
        # עדיפות-מרבית לדירוג (inf) -- אבל **עדיין נספרות** במכסה-הכוללת.
        # בגרסה הקודמת הן היו "תמיד מוצגות" בלי קשר לכמות -- זה עבד טוב
        # כשהיו רק כמה כאלה, אבל בסצנה עם הרבה כבלים/רשת-רוטטת (ראינו
        # בפועל: 316 מתוך 639) זה עקף לגמרי את הסינון. עכשיו יש מכסה-
        # אחת-משותפת (KEEP_TOP_N) לכל הקבוצה -- מדורגות/לא-מדורגות יחד.
        ranked = []
        for bbox, reason in smaller_items:
            ratio = _smaller_box_significance_ratio(reason)
            priority = ratio if ratio is not None else float("inf")
            ranked.append((priority, id(bbox)))
        ranked.sort(reverse=True)
        keep_ids = {bid for _, bid in ranked[:SMALLER_DECLUTTER_KEEP_TOP_N]}
        skip_ids = {id(bbox) for bbox, _ in smaller_items if id(bbox) not in keep_ids}

    for bbox, label, reason in labeled:
        if id(bbox) in skip_ids:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = colors[label]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{label}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(img, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


SMALLER_FOLDER_MIN_VISIBLE_RATIO = 0.10  # לא בשימוש יותר בהחלטת-התיקייה --
                                          # _smaller_box_significance_ratio (יחס, לא שטח)
                                          # עדיין קיימת ועשויה לשמש לצרכים אחרים. ראו
                                          # SMALLER_FOLDER_MIN_VISIBLE_AREA_FRAC למטה
                                          # לקריטריון-הניתוב האמיתי כיום.

# --- למה עברנו מ"יחס לגודל-אדם-צפוי" ל"שטח-מוחלט" ---
# הבעיה בקריטריון-היחס: הוא שואל "כמה קטן זה ביחס לאדם/רכב במרחק הזה" --
# אבל זו לא השאלה שרוצים לענות עליה פה. ראינו בפועל: רגב-אדמה שזז בערמת-
# עפר (בלוב אמיתי ומוצק, 72px²) הלך ל-NO_MOTION_REGIONS רק כי stated_min
# (הצפוי לאדם במרחק ההוא) היה ענק (6656px²) -- 72/6656=1% << 10%. זה מתייג
# בטעות "כתם-אמיתי-קטן-שכן-רואים" כאילו הוא "רעש-תת-סף-ראייה", רק כי
# ההשוואה נעשתה מול אדם-רחוק, לא מול "האם זה בכלל נראה בתמונה".
#
# הקריטריון הנכון: **שטח מוחלט**, יחסית לרזולוציית-הפריים -- לא לגודל-אדם.
# כתם-מוצק-אמיתי (רגב, חתול, ציפור) גדול-בהחלט מרעש-חיישן/הבהוב-דחיסה
# (בד"כ 1-4 פיקסלים בודדים), בלי קשר לכמה "קטן" הוא לעומת אדם-רחוק.
#
# כויל אמפירית מול דוגמאות אמיתיות מכמה מצלמות: הבהובי-רעש שזוהו-נכון
# כ"לא ניכר לעין" (9px² ו-16px²/25px² ב-704x576) נשארים מתחת לסף;
# כתם-אדמה-אמיתי (72px² ב-352x288) וגם רסיס-אדם-חלקי-אמיתי (440px²
# ב-704x576) עוברים מעליו -- הפרדה נקייה בין שתי הקבוצות בנתונים שנאספו
# עד כה. ערך התחלתי (לא סופי) -- אם יתגלו מקרים נוספים שסותרים, לכייל שוב.
SMALLER_FOLDER_MIN_VISIBLE_AREA_FRAC = 0.0002
SMALLER_FOLDER_MIN_VISIBLE_AREA_MIN_PX2 = 15


def _decide_alert_folder(region_verdicts, frame_area=None):
    """
    שם-התיקייה שההתראה נשמרת אליה -- **רק** ארגון-קבצים, לא משפיע בכלל
    על מה שכבר הוחלט (send_to_yolo, info.json/motion_regions נשארים
    מלאים ומדויקים כרגיל, לא משנה לאיזו תיקייה זה הלך).

    אם יש **לפחות אזור-SMALLER אחד ניכר-לעין** (שטח-בלוב מעל
    SMALLER_FOLDER_MIN_VISIBLE_AREA_FRAC/MIN_PX2, או תיבה בלי שטח-ניתן-
    לחישוב כמו "צורה קיצונית-דקה" -- תמיד נחשבת ניכרת) -- ההתראה כן הולכת
    ל-SMALLER, כמו שרוצים: עדיין רואים חתול/עלווה/רגב-אדמה/תזוזה-קטנה-
    אמיתית שם, **בלי קשר לכמה קטן זה ביחס לאדם/רכב במרחק ההוא**.

    אבל אם **כל** אזורי-ה-SMALLER הם רעש-תת-סף-ראייה מוחלט (כמה פיקסלים
    בודדים, הבהוב-חיישן/דחיסה) -- ההתראה הזו לא מכילה שום דבר שאת בכלל
    הייתה שמה לב אליו בעין, אז היא נכנסת ל-NO_MOTION_REGIONS במקום ליצור
    תיקיית-SMALLER מיותרת.
    """
    if not region_verdicts:
        return "NO_MOTION_REGIONS"
    if any(send for send, _ in region_verdicts):
        return "PERSON_CAR"
    if any("גדול מדי" in reason for _, reason in region_verdicts):
        return "BIGGER"

    visible_floor = SMALLER_FOLDER_MIN_VISIBLE_AREA_MIN_PX2
    if frame_area:
        visible_floor = max(visible_floor, frame_area * SMALLER_FOLDER_MIN_VISIBLE_AREA_FRAC)

    for _, reason in region_verdicts:
        area = _smaller_box_absolute_area(reason)
        if area is None or area >= visible_floor:
            return "SMALLER"  # יש כאן לפחות משהו ניכר-לעין
    return "NO_MOTION_REGIONS"  # כל האזורים הם רעש-תת-סף-ראייה בלבד


MAX_BATCHES_PER_CAMERA = 5  # תקרה קשיחה -- לא רק פיזור-סדר. בלי זה, ראונד-
                             # רובין ממשיך לקחת ממצלמה עסוקה בכל סיבוב, כל
                             # עוד יש לה עוד פריטים -- מצלמה אחת יכולה עדיין
                             # לתרום עשרות התראות אם יש מעט מצלמות-שונות
                             # פעילות בהרצה הזו. עכשיו כל מצלמה מוסרת מהמאגר
                             # ברגע שהגיעה לתקרה, גם אם עוד יש לה פריטים.


def _balanced_select(batches, num, max_per_camera=MAX_BATCHES_PER_CAMERA):
    """
    בוחר עד num התראות, מפזר בין מצלמות (round-robin) -- כדי שמצלמה
    "עסוקה" אחת (שיורה הרבה התראות) לא תמלא את כל המכסה לבדה ותדחוק
    את שאר המצלמות החוצה. כל מצלמה שומרת על הסדר הפנימי שלה (חדש-ראשון),
    רק מפזרים בין מצלמות שונות במקום חיתוך גלובלי פשוט של "החדשים ביותר".

    max_per_camera -- תקרה קשיחה נוספת: גם אם עוד יש למצלמה מספיק פריטים
    וגם אם עוד לא הגענו ל-num הכולל, מצלמה בודדת לא תתרום יותר מזה
    להרצה אחת. זה מה שמונע "המון תמונות מאותה מצלמה" גם כשיש מעט
    מצלמות-שונות-פעילות בהרצה הנוכחית.
    """
    by_camera = {}
    for bid, paths in batches:
        raw_cam = _raw_camera_id(os.path.basename(paths[0])) or "unknown"
        by_camera.setdefault(raw_cam, []).append((bid, paths))

    selected = []
    cameras = list(by_camera.keys())
    idx_per_camera = {cam: 0 for cam in cameras}
    while len(selected) < num and cameras:
        for cam in list(cameras):
            i = idx_per_camera[cam]
            items = by_camera[cam]
            if i >= len(items) or i >= max_per_camera:
                cameras.remove(cam)
                continue
            selected.append(items[i])
            idx_per_camera[cam] = i + 1
            if len(selected) >= num:
                break
    return selected


def _discover_camera_prefixes(s3):
    """
    מגלה את קידומות-המצלמות בבאקט בלי לסרוק אף קובץ בפועל -- דרך
    Delimiter של S3 (מהיר, לא קורא תוכן קבצים). זה מה שמאפשר לגלות
    **הרבה** מצלמות מהר, בלי לחכות לסריקה מלאה של כל הבאקט.
    """
    prefixes = []
    paginator = s3.get_paginator("list_objects_v2")

    mac_prefixes = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=SNAPSHOT_PREFIX, Delimiter="_"):
        for cp in page.get("CommonPrefixes", []):
            mac_prefixes.append(cp["Prefix"])

    for mac_prefix in mac_prefixes:
        for page in paginator.paginate(Bucket=BUCKET, Prefix=mac_prefix, Delimiter="_"):
            for cp in page.get("CommonPrefixes", []):
                prefixes.append(cp["Prefix"])

    return prefixes


def _load_cached_camera_prefixes():
    """
    מטמון של רשימת-קידומות-המצלמות, בדיוק כמו ב-batch_calibrate_all_cameras.py.
    השלב הזה (_discover_camera_prefixes) הוא בלתי-תלוי בתוכן ההתראות עצמן --
    הוא רק "אילו מצלמות בכלל קיימות בבאקט", וזה כמעט לא משתנה בין הרצה
    להרצה. גילוי מחדש בכל פעם (2,100+ מצלמות, קריאות-רשת מקוננות) הוא
    הבזבוז הכי גדול של זמן בריצה -- שימוש-חוזר במטמון חוסך את זה כמעט
    לגמרי, למעט הריצה הראשונה או פעם ביום (ראו CAMERA_PREFIX_CACHE_MAX_AGE_HOURS).
    """
    if not os.path.isfile(CAMERA_PREFIX_CACHE_FILE):
        return None
    try:
        with open(CAMERA_PREFIX_CACHE_FILE, encoding="utf-8") as f:
            cached = json.load(f)
        cached_at = datetime.fromisoformat(cached["cached_at"])
        age_hours = (datetime.utcnow() - cached_at).total_seconds() / 3600
        if age_hours > CAMERA_PREFIX_CACHE_MAX_AGE_HOURS:
            return None
        return cached["prefixes"]
    except Exception:
        return None  # מטמון פגום/לא-תואם -- מתעלמים, מגלים מחדש כרגיל


def _save_camera_prefix_cache(prefixes):
    with open(CAMERA_PREFIX_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"cached_at": datetime.utcnow().isoformat(), "prefixes": prefixes}, f)


PER_CAMERA_SCAN_CAP_FLOOR = 250      # מינימום קבצים לכל מצלמה. הועלה
                                     # משמעותית (מ-20) -- עם עשרות-אלפי
                                     # התראות כבר "נראו" (seen) מריצות
                                     # קודמות, 20 קבצים בלבד בקושי הספיקו
                                     # לעבור את מה שכבר מוכר בכל מצלמה,
                                     # וכמעט לא נשארו התראות-חדשות בפועל
                                     # -- מה שגרם לסריקה להיתקע על הרבה
                                     # מצלמות בלי למצוא כלום חדש.
PER_CAMERA_SCAN_CAP_MULTIPLIER = 5  # מרווח-ביטחון: לא סורקים בדיוק "כמה
                                     # שנדרש באופן תיאורטי" לכל מצלמה, אלא
                                     # כפול-5 מזה -- כדי לתת מקום לדלג על
                                     # התראות "seen" ישנות בלי לחזור לסרוק
                                     # את S3 שוב מייד בהרצה הבאה.

RECENT_WINDOW_DAYS = 14         # מתחילים לחפש רק מ-14 הימים האחרונים --
                                 # לא מההתחלה של כל היסטוריית המצלמה
                                 # (ראו _list_recent_camera_keys).
FALLBACK_WINDOW_DAYS = 60       # אם 14 הימים האחרונים ריקים לגמרי (למשל
                                 # מצלמה שלא הייתה פעילה לאחרונה) -- מנסים
                                 # פעם אחת נוספת עם חלון רחב יותר, לפני
                                 # שמוותרים על המצלמה הזו.


def _compute_per_camera_scan_cap(num_cameras, num_batches, images_per_batch=3):
    """
    מחשב כמה קבצים לסרוק **לכל מצלמה בנפרד**, לפי הצורך האמיתי -- לא
    תקרה גורפת קבועה לכל הבאקט (מה שהיה קודם: MaxItems=40000 לכל הבאקט
    כמקשה אחת). זה מה שגורם לזה להיות מהיר גם עם הרבה מצלמות: כל מצלמה
    נסרקת בנפרד, וכמעט תמיד רק כמה עשרות קבצים ממנה מספיקים -- כי
    הראונד-רובין (_balanced_select) ממילא לוקח לכל היותר כמה התראות
    מכל מצלמה בודדת. אם יש מעט מצלמות ביחס למכסה המבוקשת, התקרה עולה
    אוטומטית כדי שכל מצלמה תוכל לתרום יותר.
    """
    batches_needed_per_camera = max(1, -(-num_batches // max(num_cameras, 1)))  # ceil division
    return max(PER_CAMERA_SCAN_CAP_FLOOR,
               batches_needed_per_camera * images_per_batch * PER_CAMERA_SCAN_CAP_MULTIPLIER)


def _list_recent_camera_keys(s3, paginator, prefix, cap):
    """
    מביאה קבצים **מהתקופה האחרונה** של המצלמה הזו, לא מההתחלה של כל
    ההיסטוריה שלה. S3 מחזיר קבצים בסדר לקסיקוגרפי (=כרונולוגי עולה, כי
    התאריך בשם הקובץ) -- MaxItems לבד תמיד מחזיר את הקבצים **הכי ישנים**
    שנשארו תחת ה-prefix, לא את האחרונים. StartAfter מדלג ישר לאזור-זמן
    עדכני, בלי לעבור על כל מה שלפניו.

    לכל היותר **2 קריאות-רשת** לכל מצלמה (לא 4 כמו בגרסה קודמת -- זה מה
    שגרם לסריקה להיות איטית מאוד בפועל): מנסים ניחוש-פורמט אחד
    ("pullImg_" -- הפורמט הנפוץ), ורק **אם ריק** -- מנסים את הניחוש השני
    (בלי "pullImg"). אם גם זה ריק -- מוותרים על המצלמה הזו לגמרי (לא
    מנסים חלון-זמן רחב יותר) -- מספיק מצלמות אחרות כדי לשמור על גיוון,
    ולא שווה עוד קריאות-רשת על מצלמה שכנראה לא הייתה פעילה ב-14 הימים
    האחרונים.
    """
    cutoff = (datetime.utcnow() - timedelta(days=RECENT_WINDOW_DAYS)).strftime("%Y%m%d")
    for start_after in (prefix + "pullImg_" + cutoff, prefix + cutoff):
        found = []
        try:
            for page in paginator.paginate(
                Bucket=BUCKET, Prefix=prefix, StartAfter=start_after,
                PaginationConfig={"MaxItems": cap, "PageSize": 1000},
            ):
                for obj in page.get("Contents", []):
                    found.append(obj["Key"])
        except Exception:
            pass
        if found:
            return found
    return []


FAR_SCATTER_DISTANCE_THRESHOLD_M = 15.0  # אותו סף כמו FAR_DISTANCE_THRESHOLD_M ב-classify_motion.py
FAR_SCATTER_MIN_COUNT = 8      # פחות מזה -- אין מספיק "הצבעות" כדי לשפוט תבנית-פיזור בכלל
FAR_SCATTER_MIN_SPAN_FRAC = 0.30  # צריך פיזור מעל זה בשני הצירים גם-יחד (לא רק אחד) -- ראו הסבר בפונקציה
FAR_SCATTER_MAX_INDIVIDUAL_AREA_FRAC = 0.001  # תיבה בודדת מעל זה מהפריים לא נחסמת אף פעם --
                                                # ראו הסבר בפונקציה (אדם/רכב אמיתי שנקלע לקבוצה)
_DIST_RE = re.compile(r"מרחק משוער ([\d.]+)מ")


def _suppress_scattered_far_detections(motion_boxes, region_verdicts, frame_shape):
    """
    מסנן-אחרון, אחרי כל שאר ההחלטות: מזהה דפוס-נצנוץ-חום/עיוות-אווירה --
    הרבה זיהויים "רחוקים" (>=15מ', שעברו רק בזכות הרצפה-היחסית-המקלה
    ב-classify_motion.py) שמפוזרים בו-זמנית על **שטח דו-ממדי גדול**
    מהפריים -- גם לרוחב וגם לגובה.

    --- עדכון קריטי: דרוש פיזור בשני הצירים גם-יחד, לא רק אחד ---
    בגרסה הראשונה הספיק שציר אחד (רוחב **או** גובה) יהיה מפוזר. זה תפס
    בטעות רכב-רחוק-אמיתי-בודד שנוסע לאורך כביש-רקע: בין שני פריימי-
    ההתראה (כמה שניות הפרש) הרכב באמת עבר מרחק ניכר **לאורך** הכביש --
    מה שיוצר רסיסי-תזוזה שמפוזרים על אחוז גדול מ**רוחב** הפריים (הכביש
    נמשך לאורך רובו), אבל **צר מאוד בגובה** (רק פס-הכביש עצמו). ראינו
    בפועל: רכב אמיתי יצר 15 רסיסים על 76% מהרוחב אבל רק 17% מהגובה --
    ונחסם בטעות. נצנוץ-חום/עיוות-אווירה אמיתי, לעומת זאת, פוגע **בכל**
    הרקע -- מתפזר על שני הצירים גם-יחד, לא רק אחד. הדרישה עכשיו: שני
    התנאים גם-יחד (רוחב **וגם** גובה) -- לא מספיק ציר אחד.

    למה זה בטוח (בניגוד לסינון-לפי-כמות-גורף שנשקל ונדחה קודם): רכב/אדם
    אמיתי בודד, גם רחוק מאוד, לעולם לא ייצור עשרות זיהויים שמפוזרים על
    פני רוב רוחב **וגם** רוב גובה הפריים **בבת אחת** -- זה פיזיקלית
    בלתי-אפשרי לגוף אחד, גם אם הוא נע לאורך כביש-רחב-מסך.

    לכן: נוגעים **רק** בקבוצת-הזיהויים-הרחוקים-שכן-נשלחו, ורק אם היא גם
    גדולה (FAR_SCATTER_MIN_COUNT+) וגם מפוזרת-בשני-הצירים-גם-יחד
    (FAR_SCATTER_MIN_SPAN_FRAC+ ברוחב **וגם** בגובה). רכב-רחוק-אמיתי-
    בודד לאורך כביש (רוחב-גדול, גובה-צר) לא נוגע בזה בכלל וממשיך כרגיל.
    גם שליחות-קרובות/BIGGER לא מושפעות.

    הסתייגות כנה שנשארת: אם יש **כמה** רכבים-רחוקים-אמיתיים בו-זמנית
    (כביש-עמוס-רחוק), מפוזרים על פני הפריים -- זה יכול להיתפס בטעות
    כאותה תבנית. מקרה-קצה נדיר יותר מהתופעה שזה נועד לתפוס, אבל קיים.

    --- עדכון קריטי נוסף: לא חוסמים תיבה גדולה, גם בתוך קבוצה-מפוזרת ---
    ראינו בפועל: קבוצה של 23 תיבות "רחוקות ומפוזרות" הכילה גם 3 תיבות
    **ענקיות** (54,390 / 35,175 / 22,826 פיקסלים-רבוע -- אחת מהן כיסתה
    בדיוק אדם אמיתי שהלך שם) לצד 20 תיבות זעירות-אמיתיות (4-1,760px²,
    פער של פי-13+ מהגדולה-שבזעירות לקטנה-שבגדולות). הגרסה הקודמת חסמה
    את **כל** הקבוצה כמקשה אחת ברגע שזוהה דפוס-פיזור -- כולל את הגדולות.
    זה שגוי: רעש-אמיתי (נצנוץ-חום) הוא **תמיד** זעיר; תיבה גדולה שנקלעה
    לאותה קבוצה (למשל כי מיקום-האדם הוערך-בטעות כ"רחוק" ע"י גיבוי-
    האזורים הגס) היא כנראה אובייקט-אמיתי, לא רעש -- גם אם היא "נראית
    כאילו שייכת" לדפוס-הפיזור לפי מיקומה בלבד. לכן: מוציאים מהחסימה כל
    תיבה מעל FAR_SCATTER_MAX_INDIVIDUAL_AREA_FRAC מהפריים, ומדווחים
    "N זעירים" (רק הזעירות שבאמת נחסמו), לא את הכמות המקורית-כולל-הגדולות.
    """
    h, w = frame_shape[:2]
    far_sent_idx = []
    for i, (bbox, (send, reason)) in enumerate(zip(motion_boxes, region_verdicts)):
        if not send:
            continue
        m = _DIST_RE.search(reason)
        if not m:
            continue
        if float(m.group(1)) >= FAR_SCATTER_DISTANCE_THRESHOLD_M:
            far_sent_idx.append(i)

    if len(far_sent_idx) < FAR_SCATTER_MIN_COUNT:
        return region_verdicts  # קבוצה קטנה מדי כדי לשפוט תבנית-פיזור בכלל

    xs = [(motion_boxes[i][0] + motion_boxes[i][2]) / 2 for i in far_sent_idx]
    ys = [(motion_boxes[i][1] + motion_boxes[i][3]) / 2 for i in far_sent_idx]
    x_span = (max(xs) - min(xs)) / w
    y_span = (max(ys) - min(ys)) / h

    if x_span < FAR_SCATTER_MIN_SPAN_FRAC or y_span < FAR_SCATTER_MIN_SPAN_FRAC:
        # מפוזר רק בציר אחד (למשל רוחב-גדול, גובה-צר) -- זו בדיוק החתימה
        # של אובייקט-אחד-אמיתי שנע לאורך פס-צר (כביש/מסדרון), לא תופעה
        # סביבתית-כללית. ראינו בפועל: רכב אמיתי על כביש-רקע יצר 15
        # רסיסים על-פני 76% מהרוחב אבל רק 17% מהגובה -- וזה נתפס בטעות
        # בגרסה הקודמת (שדרשה "רק ציר אחד", לא שניהם). נצנוץ-חום/עיוות-
        # אווירה אמיתי מתפזר על **שני** הצירים (רוחב וגם גובה), כי הוא
        # פוגע בכל הרקע, לא רק בפס-צר אחד ממנו.
        return region_verdicts  # מפוזר בציר אחד בלבד -- כנראה אובייקט-אמיתי-נע, לא נוגעים

    frame_area = h * w
    max_individual_area = frame_area * FAR_SCATTER_MAX_INDIVIDUAL_AREA_FRAC
    new_verdicts = list(region_verdicts)
    suppressed_count = 0
    for i in far_sent_idx:
        x1, y1, x2, y2 = motion_boxes[i]
        area = abs(x2 - x1) * abs(y2 - y1)
        if area > max_individual_area:
            continue  # תיבה גדולה מדי בשביל רעש-אמיתי -- לא נוגעים, גם בתוך קבוצה-מפוזרת
        suppressed_count += 1
    if suppressed_count == 0:
        return region_verdicts  # כל מה שהיה בקבוצה היה גדול-מדי-לרעש -- כלום לא נחסם

    for i in far_sent_idx:
        x1, y1, x2, y2 = motion_boxes[i]
        area = abs(x2 - x1) * abs(y2 - y1)
        if area > max_individual_area:
            continue  # ראו הערה למעלה -- גדול מדי בשביל רעש, נשאר כמו שהיה
        new_verdicts[i] = (False, (
            f"זוהו {suppressed_count} אזורי-'תזוזה-רחוקה' זעירים מפוזרים על-פני "
            f"{max(x_span, y_span):.0%} מהפריים בו-זמנית -- דפוס אופייני "
            f"לנצנוץ-חום/עיוות-אווירה על הרקע, לא לאובייקט בודד; לא נשלח ליולו"
        ))
    return new_verdicts


def main():
    import time as _time
    t_start = _time.time()
    print(f"[0.0s] מתחיל, מתחבר ל-S3...")

    from botocore.config import Config
    s3 = boto3.client(
        "s3", region_name=REGION,
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}),
    )
    print(f"[{_time.time()-t_start:.1f}s] מחובר.")

    print(f"מגלה קידומות-מצלמות ב-S3 (מהיר, בלי לסרוק קבצים)...")
    t_discover_start = _time.time()
    camera_prefixes = _load_cached_camera_prefixes()
    if camera_prefixes is not None:
        print(f"[{_time.time()-t_discover_start:.1f}s] נטען ממטמון: {len(camera_prefixes)} מצלמות "
              f"(למחיקת המטמון והשוואה מחדש: מחקו את הקובץ {CAMERA_PREFIX_CACHE_FILE}).")
    else:
        try:
            camera_prefixes = _discover_camera_prefixes(s3)
        except Exception as e:
            print(f"שגיאה בגילוי מצלמות ({e.__class__.__name__}): {e}")
            print("זו כנראה תקלת רשת -- נסו שוב, או בדקו את החיבור.")
            return
        _save_camera_prefix_cache(camera_prefixes)
        print(f"[{_time.time()-t_discover_start:.1f}s] נמצאו {len(camera_prefixes)} מצלמות (נשמר במטמון).")

    per_camera_cap = _compute_per_camera_scan_cap(len(camera_prefixes), NUM_BATCHES)
    print(f"סורק עד {per_camera_cap} קבצים לכל מצלמה בנפרד, מ-{RECENT_WINDOW_DAYS} הימים האחרונים "
          f"({len(camera_prefixes)} מצלמות, {NUM_BATCHES} התראות מבוקשות)...")
    # מערבבים את סדר-הסריקה בכל הרצה -- אחרת, בגלל עצירה-מוקדמת (למטה),
    # תמיד אותן כמה מצלמות ראשונות ברשימה (מהגילוי/מהמטמון, סדר קבוע)
    # מספיקות למכסה, ושאר אלפי-המצלמות אף פעם לא נסרקות. ערבוב = גיוון
    # אמיתי בין הרצות, בלי לוותר על העצירה-המוקדמת (עדיין חוסכת זמן).
    camera_prefixes = list(camera_prefixes)
    random.shuffle(camera_prefixes)
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    seen = _load_seen()
    t_scan_start = _time.time()
    EARLY_EXIT_CHECK_EVERY = 5  # כל כמה מצלמות בודקים אם כבר יש מספיק --
                                 # לא בודקים אחרי כל מצלמה בודדת, כדי
                                 # שהבדיקה עצמה (קיבוץ-להתראות) לא תהפוך
                                 # בעצמה לצוואר-בקבוק על הרבה מצלמות.
    for i, prefix in enumerate(camera_prefixes):
        try:
            camera_keys = _list_recent_camera_keys(s3, paginator, prefix, per_camera_cap)
            keys.extend(camera_keys)
        except Exception as e:
            print(f"  [!] שגיאה בסריקת {prefix}: {e}")
        if (i + 1) <= 3 or (i + 1) % 10 == 0:
            elapsed = _time.time() - t_scan_start
            print(f"  [{elapsed:.1f}s] ...נסרקו {i + 1}/{len(camera_prefixes)} מצלמות, "
                  f"{len(keys)} קבצים עד כה...")

        # בדיקת-עצירה-מוקדמת: אם כבר יש מספיק התראות חדשות (לא "seen"),
        # אין טעם להמשיך לסרוק עוד מצלמות -- עוצרים כאן, לא ממתינים
        # לסיים את כל הרשימה.
        #
        # חשוב: לא מספיק לבדוק "כמה התראות-גולמיות יש בסה"כ" -- כי
        # _balanced_select מגביל כל מצלמה ל-MAX_BATCHES_PER_CAMERA (5).
        # ראינו בפועל: 745 גולמיות אחרי 10 מצלמות (מעל 500!) נראו "מספיק"
        # -- אבל מתוכן רק 9 מצלמות שונות תרמו, אז אחרי ההגבלה-ל-5-לכל-
        # מצלמה נשארו רק 45 בפועל, במקום 500. הבדיקה חייבת להעריך את
        # התפוקה **אחרי** ההגבלה -- לא רק את הסכום הגולמי -- לפני שעוצרים.
        if (i + 1) % EARLY_EXIT_CHECK_EVERY == 0 or (i + 1) == len(camera_prefixes):
            trial_batches = _group_into_batches(keys)
            trial_new = [b for b in trial_batches if b[0] not in seen]
            per_camera_counts = {}
            for bid, paths in trial_new:
                raw_cam = _raw_camera_id(os.path.basename(paths[0])) or "unknown"
                per_camera_counts[raw_cam] = per_camera_counts.get(raw_cam, 0) + 1
            estimated_post_cap = sum(min(c, MAX_BATCHES_PER_CAMERA) for c in per_camera_counts.values())
            if estimated_post_cap >= NUM_BATCHES:
                elapsed = _time.time() - t_scan_start
                print(f"  [{elapsed:.1f}s] כבר נמצאו {len(trial_new)} התראות חדשות ב-{len(per_camera_counts)} "
                      f"מצלמות (~{estimated_post_cap} אחרי הגבלת-{MAX_BATCHES_PER_CAMERA}-לכל-מצלמה -- מספיק) "
                      f"אחרי {i + 1}/{len(camera_prefixes)} מצלמות -- עוצרים כאן, לא סורקים את השאר.")
                break
    print(f"[{_time.time()-t_scan_start:.1f}s לסריקה] נמצאו {len(keys)} קבצים, מקבץ להתראות...")

    batches = _group_into_batches(keys)
    batches = [(bid, paths) for bid, paths in batches if bid not in seen]
    batches = _balanced_select(batches, NUM_BATCHES)
    print(f"{len(batches)} התראות חדשות לעיבוד (מפוזרות בין מצלמות).")

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    processed_bids = []

    for bid, s3_keys in batches:
        try:
            raw_cam = _raw_camera_id(os.path.basename(s3_keys[0]))
            if raw_cam is None:
                continue
            camera_id = _normalize_camera_id(raw_cam)

            safe_bid = _safe(bid)
            local_dir = os.path.join(DOWNLOAD_DIR, safe_bid)
            os.makedirs(local_dir, exist_ok=True)

            local_paths = []
            for i, key in enumerate(s3_keys):
                local_path = os.path.join(local_dir, f"{i}.jpg")
                try:
                    obj = s3.get_object(Bucket=BUCKET, Key=key)
                    data = obj["Body"].read()
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    _imwrite_unicode(local_path, img)
                    local_paths.append(local_path)
                except Exception as e:
                    print(f"  [!] נכשל בהורדת {key}: {e}")

            if len(local_paths) < 2:
                continue

            _ensure_calibration(camera_id, local_paths)
            calibration_path = os.path.join(CALIBRATIONS_DIR, camera_id, "calibration.json")
            if not os.path.exists(calibration_path):
                print(f"  [{camera_id}] כיול נכשל -- מדלג על ההתראה הזו.")
                continue
            with open(calibration_path, encoding="utf-8") as f:
                calibration = json.load(f)

            frames = [_imread_unicode(p) for p in local_paths]
            frames = [f for f in frames if f is not None]

            osd_pool = _gather_frame_pool_for_osd(raw_cam)
            static_osd_mask = ensure_osd_mask(camera_id, osd_pool)
            if static_osd_mask is None and len(osd_pool) < MIN_FRAMES_FOR_CALIBRATION:
                print(f"  [{camera_id}] עוד אין מספיק תמונות-שונות-בזמן לכיול-OSD "
                      f"({len(osd_pool)}/{MIN_FRAMES_FOR_CALIBRATION}) -- משתמש בהיוריסטיקה הישנה בינתיים.")

            motion_boxes, global_coverage, motion_mask, motion_diff, motion_thr = find_motion_regions(
                frames, static_osd_mask=static_osd_mask
            )
            # מסווגים זרעים קומפקטיים -- בלי מיזוג-המשך/הרחבה לפני ההחלטה
            # (אלה מחקו תנועה אמיתית בשקט). הרחבה רק לציור.
            high_disturbance = (global_coverage > GLOBAL_DISTURBANCE_THRESHOLD
                                 or len(motion_boxes) > MANY_REGIONS_DISTURBANCE_THRESHOLD)

            region_verdicts = []
            for bbox in motion_boxes:
                fill = _bbox_motion_fill(bbox, motion_mask)
                send, reason = should_send_to_yolo(bbox, calibration, motion_fill=fill)
                region_verdicts.append((send, reason))

            region_verdicts = _suppress_scattered_far_detections(
                motion_boxes, region_verdicts, frames[0].shape
            )

            decision_folder = _decide_alert_folder(
                region_verdicts, frame_area=frames[0].shape[0] * frames[0].shape[1]
            )

            out_dir = os.path.join(RESULTS_DIR, decision_folder, safe_bid)
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy(local_paths[0], os.path.join(out_dir, "0.jpg"))
            shutil.copy(local_paths[-1], os.path.join(out_dir, "1.jpg"))

            draw_boxes = _expand_boxes_to_motion_extent(
                motion_boxes, motion_diff, motion_mask, motion_thr, frames[0].shape
            )
            annotated = draw_annotated_image(frames[-1], draw_boxes, region_verdicts, high_disturbance)
            _imwrite_unicode(os.path.join(out_dir, "annotated.jpg"), annotated)

            info = {
                "camera_id": camera_id,
                "image_size": calibration.get("image_size"),
                "global_coverage_ratio": round(global_coverage, 3),
                "high_disturbance_scene": high_disturbance,
                "motion_regions": [
                    {"bbox_xyxy": list(bbox), "send_to_yolo": send, "reason": reason}
                    for bbox, (send, reason) in zip(motion_boxes, region_verdicts)
                ],
            }
            with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)

            print(f"  {safe_bid:<40} [{camera_id}]  {len(motion_boxes)} אזורי תזוזה  "
                  f"-> {decision_folder}")

            processed_bids.append(bid)
        except Exception as e:
            # רשת-ביטחון: תקלה בהתראה בודדת (מסכה לא-תואמת, קובץ-פגום,
            # כל דבר בלתי-צפוי) לא אמורה להפיל את כל ריצת-500-ההתראות --
            # מדווחים ועוברים להתראה הבאה, במקום Traceback שעוצר הכל.
            print(f"  [!] שגיאה בלתי-צפויה בהתראה {bid} -- מדלגים עליה וממשיכים "
                  f"({e.__class__.__name__}: {e})")
            continue

    seen.update(processed_bids)
    _save_seen(seen)

    print(f"\nהסתיים. {len(processed_bids)} התראות עובדו. התוצאות בתיקיית '{RESULTS_DIR}'.")


if __name__ == "__main__":
    main()