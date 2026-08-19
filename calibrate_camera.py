"""
calibrate_camera.py

גרסת DA3METRIC-LARGE בלבד -- בלי Gemini, בלי MiDaS.

DA3METRIC-LARGE (ByteDance, דרך Replicate) הוא מודל עומק ייעודי שנותן
ישירות מפת עומק **מטרית** (מרחק אמיתי במטרים) לכל פיקסל, בקריאת API אחת.
זה מבטל שני שלבים שהיו מקור לבאגים בגרסה הקודמת (Gemini+MiDaS):

  1. זיהוי ואימות עוגנים סמנטיים (grounding) -- אין יותר "עוגן קרוב"/
     "עוגן רחוק" שצריך Gemini כדי למצוא ולאמת. DA3 כבר מטרי מהקצה
     לקצה, אין מה לכייל.
  2. פתרון קו-כיול ליניארי (1/distance = m*rel + c) בין עומק-יחסי
     למטרים -- שיכול היה לחצות אפס ולתת מרחקים אבסורדיים (ראו ההיסטוריה
     המתועדת ב-tolerance_config.py). אין יותר "עומק יחסי" בכלל.

**"אזורים" (regions)** -- בגרסה הקודמת אלה היו פוליגונים סמנטיים
שGemini סימן ("קיר שמאלי", "כביש קרוב"). כאן, מכיוון ש-DA3 הוא מודל
עומק טהור ולא מזהה סמנטיקה, ה"אזורים" הם **רצועות אופקיות גיאומטריות
פשוטות** לפי טווח-מרחק בפועל מהמפה המטרית -- מכסות את כל התמונה
מעצם הבנייה (בלי "חורים" ובלי צורך בלולאת-השלמה ל-Gemini כמו קודם).
classify_motion.py משתמש בשדה "zone" רק לתצוגה/לוג, לא להחלטה -- אז
שינוי משמעות השדה (משם-סמנטי לשם-רצועה) לא משפיע על שום לוגיקה.

הרצה:
    python calibrate_camera.py path/to/image.jpg CAMERA_ID

דורש: REPLICATE_API_TOKEN בסביבה (שירות בתשלום-לפי-קריאה).
"""

import os
import sys
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv

from tolerance_config import (
    MIN_PLAUSIBLE_DISTANCE_M, MAX_PLAUSIBLE_DISTANCE_M,
    size_bounds_for_distance,
)
from da3_depth import compute_metric_depth_map, sample_depth_at, sample_depth_in_polygon

load_dotenv()

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrations")
MODEL = "david20321/depth-anything-v3-metric-large:e3523ab17a5e6f0e279933a6afdde67efe130bb9e7753cafc52a4b082257f46b"  # גרסה מוצמדת, ראו da3_depth.py

PERSON_HEIGHT_M = (1.5, 1.95)
PERSON_WIDTH_M = (0.35, 0.65)
VEHICLE_WIDTH_M = (0.6, 2.9)
VEHICLE_LENGTH_M = (1.5, 12.0)

CELL_PX = 32          # גודל תא בטבלת הגודל העדינה (זהה לגרסה הקודמת)
N_DEPTH_BANDS = 8      # מספר הרצועות האופקיות ל"regions" (גיבוי)

# בדיקת-עקביות-פנימית לכל תא (32x32 פיקסל): משטח מוצק אמיתי (רצפה/קיר)
# נותן עומק כמעט-אחיד בין פיקסל לפיקסל בתוך תא כזה. זכוכית/השתקפות נותנת
# עומק **לא-עקבי** באותו תא (חלק "רואה" את משטח-הזכוכית הקרוב, חלק "רואה"
# דרכה החוצה) -- גם אם המדיאן של התא יוצא מספר "סביר" כשלעצמו (למשל 3.1מ'),
# זה מסתיר תא מבולבל, לא תא אמין. סף הדוק בהרבה מ-_distance_range_ok
# (שבודק רצועה שלמה, 15.0) כי תא של 32x32 פיקסל אמור להיות עקבי-הרבה-יותר
# מרצועה אופקית שלמה שיכולה לחצות אובייקטים שונים לגמרי.
CELL_MAX_INTERNAL_DEPTH_RATIO = 3.0

# --- בדיקת-שפיות גלובלית -- טווח-עומק על כל התמונה, לא תא-בתא ---
# תיקון-העקביות-הפנימית (למעלה) תופס תא בודד שמפוזר-פנימית (זכוכית),
# אבל לא תופס מקרה חמור-יותר: כל התמונה כולה מוגבלת לטווח-מרחקים צר-
# בלתי-סביר, כשכל תא בפני עצמו עקבי-פנימית (לא מפוזר) אבל כולם ביחד
# טועים באותו כיוון. ראינו בפועל: מצלמת-פיש-איי מעל חצר-בנייה עם קירות-
# פח מגולוון חוזרים-על-עצמם -- כל 396 התאים בין 0.8 ל-1.8 מ', כשבתמונה
# יש בבירור גם משאיות קרובות וגם אדם רחוק-מאוד.
#
# --- למה יחס-קצוות (p95/p5), לא "כמה קרוב לחציון" ---
# ניסינו גם בדיקה של "כמה אחוז מהפיקסלים קרובים לחציון" -- אבל היא לא
# תפסה את המקרה האמיתי: הפיקסלים בתוך מצלמת-הפח **כן** התפזרו על פני כל
# 0.8-1.8 (לא נדבקו לערך אחד), רק שהטווח-הכולל היה צר-בלתי-סביר לסצנה.
# זה בדיוק מה שיחס-קצוות (p95/p5) מודד נכון: "כמה רחוק הקצה-העליון מהקצה-
# התחתון", לא "כמה מרוכזים הערכים סביב האמצע". יחס נמוך = טווח-כולל צר.
#
# חשוב: זה תקין כאן (על depth_map **טרי** ישירות מ-Replicate) בניגוד
# לניסיון-דומה בסקריפט-הסריקה-הרטרואקטיבי על כיולים **ישנים** -- שם p5
# יכול ליפול בטעות על "רצפת-דחייה" מלאכותית של MIN_PLAUSIBLE_DISTANCE_M
# הישן (תאים מתחת ל-3.0 נזרקו לגמרי בעבר, כך שהניצולים מתקבצים סביב
# 3.0 בלי שזו מדידה אמיתית). כאן, על מפה טרייה שעוד לא עברה שום סינון-
# היסטורי, אין את הזיהום הזה -- p5/p95 גולמי לגמרי בטוח.
GLOBAL_MIN_DEPTH_SPREAD_RATIO = 3.0


def _global_depth_spread_ok(depth_map, min_ratio=GLOBAL_MIN_DEPTH_SPREAD_RATIO):
    p5 = float(np.percentile(depth_map, 5))
    p95 = float(np.percentile(depth_map, 95))
    if p5 <= 0:
        return False, 0.0
    ratio = p95 / p5
    return ratio >= min_ratio, ratio


def _distance_range_ok(dist_min, dist_max, max_ratio=15.0):
    """
    בדיקת שפיות: אם טווח המרחק באזור רחב באופן קיצוני -- סימן שיש רעש
    עומק חמור באזור הזה (למשל שקיפות/השתקפות שמבלבלת את DA3), לא שכיול
    לא אמין (אין יותר כיול-קו בכלל בגרסה הזו) -- לכן דוחים את האזור.
    """
    if dist_min <= 0:
        return False
    return (dist_max / dist_min) <= max_ratio


# עדיין צריך FOCAL_PX (מטרים->פיקסלים על המסך) למרות שיש עומק מטרי אמיתי:
# גודל האובייקט *בתמונה* (פיקסלים) תלוי במרחק המוקד של המצלמה הספציפית,
# לא רק במרחק הפיזי. אותה הערכה גסה כמו בגרסה הקודמת.
FOCAL_PX = 461


def _size_ranges_from_distance(dist_min, dist_max):
    p_sizes = [FOCAL_PX * h / d for h in PERSON_HEIGHT_M for d in (dist_min, dist_max)]
    v_sizes = [FOCAL_PX * w / d for w in VEHICLE_WIDTH_M for d in (dist_min, dist_max)]
    p_areas = [(FOCAL_PX * h / d) * (FOCAL_PX * w / d)
               for h in PERSON_HEIGHT_M for w in PERSON_WIDTH_M for d in (dist_min, dist_max)]
    v_areas = [(FOCAL_PX * w / d) * (FOCAL_PX * l / d)
               for w in VEHICLE_WIDTH_M for l in VEHICLE_LENGTH_M for d in (dist_min, dist_max)]
    return (
        {"min": round(min(p_sizes), 1), "max": round(max(p_sizes), 1)},
        {"min": round(min(v_sizes), 1), "max": round(max(v_sizes), 1)},
        {"min": round(min(p_areas), 1), "max": round(max(p_areas), 1)},
        {"min": round(min(v_areas), 1), "max": round(max(v_areas), 1)},
    )


def _build_depth_bands(depth_map, frame_area, frame_w, frame_h, n_bands=N_DEPTH_BANDS):
    """
    בונה "regions" -- רצועות אופקיות פשוטות שמכסות את כל התמונה (בלי
    שום פער, מעצם הבנייה), כל אחת עם טווח-מרחק וטווחי-גודל צפויים.

    למה רצועות אופקיות ולא צורה חופשית: בלי סמנטיקה (Gemini) אין דרך
    "לדעת" איפה קיר נגמר וכביש מתחיל -- אבל גם אין בזה צורך, כי
    classify_motion.py משתמש ב-regions רק כגיבוי גס (כש-size_grid
    המדויק חסר לתא הספציפי), לא לזיהוי סמנטי. רצועה אופקית שלמה, ממוינת
    לפי המרחק החציוני שלה, נותנת בדיוק את אותו מידע פונקציונלי.
    """
    band_h = max(1, frame_h // n_bands)
    regions = []
    for i in range(n_bands):
        y0 = i * band_h
        y1 = frame_h if i == n_bands - 1 else (i + 1) * band_h
        if y0 >= y1:
            continue
        strip = depth_map[y0:y1, :]
        dist_min = float(np.percentile(strip, 2))
        dist_max = float(np.percentile(strip, 98))

        dist_min = max(dist_min, MIN_PLAUSIBLE_DISTANCE_M)
        dist_max = min(max(dist_max, dist_min), MAX_PLAUSIBLE_DISTANCE_M)
        if not _distance_range_ok(dist_min, dist_max):
            continue

        p_h, v_w, p_a, v_a = _size_ranges_from_distance(dist_min, dist_max)
        smallest_required = min(p_a["min"], v_a["min"])
        if smallest_required > frame_area:
            continue

        regions.append({
            "zone": f"depth_band_{i}",  # שם טכני בלבד -- אין משמעות סמנטית, ראו docstring
            "polygon": [[0, y0], [frame_w, y0], [frame_w, y1], [0, y1]],
            "distance_range_m": {"near": round(dist_min, 1), "far": round(dist_max, 1)},
            "expected_person_height_px_range": p_h,
            "expected_vehicle_width_px_range": v_w,
            "expected_person_area_px2_range": p_a,
            "expected_vehicle_area_px2_range": v_a,
        })
    return regions


def _build_size_grid(depth_map, frame_area):
    """
    זהה בעיקרון לגרסה הקודמת -- טבלה עדינה (CELL_PX x CELL_PX) עם הגודל
    הצפוי לאדם/רכב בכל תא. ההבדל: אין יותר "עומק יחסי -> 1/distance"
    (m*rel+c), כי depth_map כאן **כבר** במטרים ישירות מ-DA3.
    שימו לב לכיוון: ב-DA3 (בניגוד ל-MiDaS) ערך גדול יותר = **רחוק** יותר.
    """
    h, w = depth_map.shape
    rows = (h + CELL_PX - 1) // CELL_PX
    cols = (w + CELL_PX - 1) // CELL_PX

    raw_dist = np.zeros((rows, cols), dtype=np.float64)
    internal_ratio = np.zeros((rows, cols), dtype=np.float64)
    for row in range(rows):
        for col in range(cols):
            y0, y1 = row * CELL_PX, min((row + 1) * CELL_PX, h)
            x0, x1 = col * CELL_PX, min((col + 1) * CELL_PX, w)
            block = depth_map[y0:y1, x0:x1]
            raw_dist[row, col] = float(np.median(block))
            # עקביות-פנימית: פיזור הפיקסלים הגולמיים בתוך התא (לפני מדיאן),
            # לא רק הערך-המרכזי -- ראו CELL_MAX_INTERNAL_DEPTH_RATIO למעלה.
            p10 = float(np.percentile(block, 10))
            p90 = float(np.percentile(block, 90))
            internal_ratio[row, col] = (p90 / p10) if p10 > 0 else float("inf")

    # אותה החלקה מרחבית (מדיאן 3x3) כמו בגרסה הקודמת -- עדיין רלוונטית:
    # תא בודד בסביבה חזותית קשה (שקיפות/השתקפות) יכול לקבל ערך שגוי
    # מ-DA3 בדיוק כמו שקרה עם MiDaS.
    smoothed_dist = np.zeros_like(raw_dist)
    for row in range(rows):
        for col in range(cols):
            r0, r1 = max(0, row - 1), min(rows, row + 2)
            c0, c1 = max(0, col - 1), min(cols, col + 2)
            smoothed_dist[row, col] = np.median(raw_dist[r0:r1, c0:c1])

    grid = []
    for row in range(rows):
        grid_row = []
        for col in range(cols):
            dist = float(smoothed_dist[row, col])
            if dist <= 0:
                grid_row.append(None)
                continue
            if dist < MIN_PLAUSIBLE_DISTANCE_M or dist > MAX_PLAUSIBLE_DISTANCE_M:
                grid_row.append(None)
                continue
            if internal_ratio[row, col] > CELL_MAX_INTERNAL_DEPTH_RATIO:
                # תא לא-עקבי-פנימית (כנראה זכוכית/השתקפות) -- המדיאן עצמו
                # יכול להיראות "סביר" (למשל 3.1מ') אבל מסתיר פיזור-פיקסלים
                # גדול בתוכו. לא סומכים עליו, בדיוק כמו מרחק-מחוץ-לטווח.
                grid_row.append(None)
                continue

            bounds = size_bounds_for_distance(dist, frame_area)
            if bounds is None:
                grid_row.append(None)
                continue
            min_area, max_area = bounds

            grid_row.append({
                "dist_m": round(dist, 1),
                "min_area_px2": round(min_area, 1),
                "max_area_px2": round(max_area, 1),
            })
        grid.append(grid_row)

    return {"cell_px": CELL_PX, "rows": rows, "cols": cols, "cells": grid}


def _save_depth_heatmap(depth_map, out_path):
    """שומר heatmap של מפת העומק -- זהה בעיקרון לגרסה הקודמת. שימו לב:
    כאן ערך גבוה = רחוק, אז הקולורמאפ יופיע 'הפוך' יחסית להיסטגרם MiDaS
    הישן אם משווים עין-בעין -- זה תקין, זה רק שינוי קונבנציה."""
    import cv2
    norm = depth_map - depth_map.min()
    if norm.max() > 0:
        norm = norm / norm.max()
    norm_u8 = (norm * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
    cv2.imwrite(out_path, heatmap)


def _try_calibrate_from_image(image_path):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    print(f"  מנסה {image_path} (גודל {w}x{h})...")

    print("    קורא ל-DA3METRIC-LARGE (Replicate)...")
    try:
        depth_map = compute_metric_depth_map(image_path)
    except Exception as e:
        print(f"    שגיאה בקריאה ל-DA3METRIC-LARGE ({e.__class__.__name__}): {e}")
        return None, None, None

    if depth_map.shape != (h, w):
        print(f"    אזהרה: גודל מפת העומק ({depth_map.shape}) שונה מגודל התמונה "
              f"({h},{w}) -- מדלגים על התמונה הזו.")
        return None, None, None

    spread_ok, spread_ratio = _global_depth_spread_ok(depth_map)
    if not spread_ok:
        print(f"    אזהרה: טווח-העומק על כל התמונה צר-מדי (p95/p5={spread_ratio:.2f}, "
              f"דורש {GLOBAL_MIN_DEPTH_SPREAD_RATIO}+) -- DA3 כנראה לא הבדיל קרוב "
              f"מרחוק בתמונה הזו (משטח חוזר-על-עצמו/פיש-איי?) -- כל הכיול נפסל.")
        return None, None, None

    regions = _build_depth_bands(depth_map, w * h, w, h)
    if not regions:
        print("    אף רצועת-עומק לא הניבה כיול תקין.")
        return None, None, None

    print("    בונה טבלת גודל-צפוי עדינה (לכל תא, לפי המרחק המדויק)...")
    size_grid = _build_size_grid(depth_map, w * h)

    calibration = {
        "camera_height_assessment": "",  # אין יותר תיאור-סצנה טקסטואלי -- DA3 לא נותן כזה
        "reference_object_near": None,   # אין יותר עוגנים -- לא נדרשים
        "reference_object_far": None,
        "midas_fit": None,               # אין יותר קו-כיול -- הפלט כבר מטרי
        "low_confidence": False,
        "regions": regions,
        "size_grid": size_grid,
        "image_size": {"width": w, "height": h},
        "source": "da3_metric_depth",
        "model": MODEL,
    }
    return calibration, image, depth_map


def calibrate(image_paths, camera_id):
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    if not os.environ.get("REPLICATE_API_TOKEN"):
        print("שגיאה: לא נמצא REPLICATE_API_TOKEN.")
        sys.exit(1)

    calibration = image = depth_map = None
    for path in image_paths:
        result = _try_calibrate_from_image(path)
        if result[0] is not None:
            calibration, image, depth_map = result
            break

    if calibration is None:
        print(f"נכשל: אף אחת מ-{len(image_paths)} התמונות שנוסו לא הניבה כיול תקין. "
              f"לא נשמר כיול למצלמה '{camera_id}'.")
        return None

    calibration["camera_id"] = camera_id

    camera_dir = os.path.join(OUTPUT_DIR, camera_id)
    os.makedirs(camera_dir, exist_ok=True)
    json_path = os.path.join(camera_dir, "calibration.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(calibration, f, ensure_ascii=False, indent=2)
    print(f"נשמר: {json_path}")

    visual_path = os.path.join(camera_dir, "visual.jpg")
    draw_overlay(image, calibration["regions"], visual_path)
    print(f"נשמר: {visual_path}")

    depth_path = os.path.join(camera_dir, "depth_heatmap.jpg")
    _save_depth_heatmap(depth_map, depth_path)
    print(f"נשמר: {depth_path}  <- זו ההוכחה החזותית למה DA3 רואה")

    return calibration


def draw_overlay(image, regions, out_path):
    """זהה לגמרי לגרסה הקודמת -- לא נדרש שינוי, כי סכימת ה-region לא השתנתה."""
    img = image.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    colors = [(93, 202, 165), (239, 159, 39), (224, 105, 47), (226, 75, 74),
              (150, 110, 220), (60, 160, 220)]

    font = None
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arial.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(path, max(13, img.width // 65))
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    from tolerance_config import TOLERANCE_SMALL, TOLERANCE_LARGE

    for i, region in enumerate(regions):
        pts = [tuple(p) for p in region["polygon"]]
        color = colors[i % len(colors)]
        draw.polygon(pts, fill=(*color, 55), outline=(*color, 255))

        p = region["expected_person_height_px_range"]
        v = region["expected_vehicle_width_px_range"]
        p_min, p_max = p["min"] * (1 - TOLERANCE_SMALL), p["max"] * (1 + TOLERANCE_LARGE)
        v_min, v_max = v["min"] * (1 - TOLERANCE_SMALL), v["max"] * (1 + TOLERANCE_LARGE)
        d = region["distance_range_m"]

        label = (f"{region['zone']}  |  {d['near']}-{d['far']}m  |  "
                 f"person: {p_min:.0f}-{p_max:.0f}px  |  car: {v_min:.0f}-{v_max:.0f}px")

        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        min_y = min(p[1] for p in pts)
        text_y = max(min_y + 6, cy - 10)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        text_x = max(4, min(cx - tw / 2, img.width - tw - 8))
        draw.rectangle([text_x - 4, text_y, text_x + tw + 4, text_y + th + 8], fill=(0, 0, 0, 190))
        draw.text((text_x, text_y + 3), label, fill=(255, 255, 255, 255), font=font)

    img.save(out_path, quality=92)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("שימוש: python calibrate_camera.py path/to/image.jpg CAMERA_ID")
        sys.exit(1)
    calibrate(sys.argv[1], sys.argv[2])