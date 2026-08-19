"""
classify_motion.py

זה הקובץ שמשתמשים בו על כל תמונה/תנועה עתידית מאותה מצלמה, אחרי
שכבר יש calibration.json (מ-calibrate_camera.py). לא שולח כלום ל-Gemini
או ל-MiDaS יותר -- הכל מקומי, מיידי, בלי עלות.

**עדיפות ראשונה: טבלת הגודל העדינה (size_grid)** -- לכל תא קטן
(32x32 פיקסל) יש גודל צפוי מדויק, מבוסס על המרחק **הספציפי** של אותו
תא (לפי מפת העומק של MiDaS בזמן הכיול). זה פותר בעיה אמיתית: אזור
שלם (פוליגון) יכול להכיל גם קצה קרוב וגם קצה רחוק, ולכן תמיד "מקל"
מדי (לוקח את המינימום הכי נוח מתוך כל הטווח). התא הספציפי לא סובל
מהבעיה הזו -- אם התנועה קרובה למצלמה, התא שם ידרוש גודל גדול בהתאם,
בלי "לברוח" לטווח של קצה רחוק יותר.

אם התא הישיר הוא None (MiDaS לא נתן שם ערך אמין) -- לפני שנופלים
לגיבוי-האזורים, מנסים למלא אותו בזמן-אמת לפי שכן קרוב ותקין
(_find_neighbor_cell) -- ראו שם להסבר המלא.

**גיבוי: מערכת האזורים (regions)** -- משמשת רק אם גם התא הספציפי וגם
מילוי-השכנים לא הניבו כלום -- fallback זהיר יותר, לא ראשי.

הכלל: שולחים ליולו תמיד, חוץ ממקרה שבו השטח פיזית בלתי אפשרי -- קטן
מכל מה שיכול להיות שם (עם מרווח), או גדול מכל מה שיכול להיות שם.
בנוסף: כתם "בטווח רכב" אבל גדול מאדם + מילוי-תנועה נמוך (עלווה/תאורה
באופק) מסווג כ-BIGGER ולא נשלח.

הרצה לבדיקה:
    python classify_motion.py calibration.json x1 y1 x2 y2
"""

import sys
import json

from tolerance_config import (
    TOLERANCE_SMALL, TOLERANCE_LARGE,
    MIN_PLAUSIBLE_DISTANCE_M, MAX_PLAUSIBLE_DISTANCE_M,
    FOCAL_PX, PERSON_HEIGHT_M, PERSON_WIDTH_M,
    size_bounds_for_distance, TOO_SMALL_HARD_FLOOR_RATIO,
)

NEIGHBOR_SEARCH_RADIUS = 2  # כמה תאים בכל כיוון לחפש שכן תקין, אם התא הישיר None

# רוחב-מוחלט (בפיקסלים) שמתחתיו צורה-דקה-ומוארכת נחשבת "כבל/מוט", לא אדם.
# תלוי-רזולוציה (אחוז מהממד-הקצר של הפריים) כדי שלא יהיה קבוע-גורף לכל
# מצלמה -- אדם ב-1920x1088 יכול להיות ברוחב 69px ועדיין להיות אדם אמיתי
# (ראינו בפועל: מסדרון צר, יחס-גובה/רוחב 5.1:1 שנפסל בטעות כ"כבל" למרות
# שהרוחב המוחלט (69px) גדול בהרבה מכל כבל/מוט אמיתי).
NARROW_DIM_ABS_FLOOR_FRAC = 0.015
NARROW_DIM_ABS_FLOOR_MIN_PX = 12

# כתם רחוק יכול להיות "בטווח רכב" (משאית 12מ' בכיול) אבל בפועל שינוי
# תאורה/עלווה: שטח גדול מאדם + מילוי תנועה נמוך בתוך ה-bbox → BIGGER.
# 0.25: אחרי הרחבת-bbox אדם אמיתי נשאר ~29%+; עלווה באופק ~16%.
LOW_MOTION_FILL_FOR_BIGGER = 0.10  # הוקטן מ-0.25: טרקטור/ציוד-כבד אמיתי (עם זרוע,
                                     # גלגלים, חללים) קיבל מילוי 23% ונפסל בטעות
                                     # כ"עלווה/הבהוב-אור" -- 25% היה גבוה מדי וחפף
                                     # עם ציוד-כבד לגיטימי, לא רק דיפוזיה אמיתית


def load_calibration(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _point_in_polygon(x, y, poly):
    """מימוש בסיסי של ray casting -- לא דורש תלות בספריות חיצוניות."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def find_region(x_mid, y_mid, calibration):
    """מוצא את האזור (פוליגון) שבתוכו נמצאת נקודת האמצע של התנועה --
    משמש רק כגיבוי, אם התא הספציפי בטבלה העדינה לא תקין וגם מילוי-שכנים
    לא הניב כלום."""
    for region in calibration.get("regions", []):
        if _point_in_polygon(x_mid, y_mid, region["polygon"]):
            return region
    return None


def _cell_from_distance(dist, frame_area):
    """בונה מילון-תא (dist_m, min_area_px2, max_area_px2) עבור מרחק נתון --
    אותה נוסחה בדיוק שמשמשת בכיול עצמו (size_bounds_for_distance), כדי
    שתא שממולא כאן בזמן-ריצה (ראו _find_neighbor_cell) יהיה זהה במבנה
    ובחישוב לתא שנשמר בפועל בזמן הכיול.

    מחזיר None אם המרחק מחוץ לטווח שבו בכלל אפשר להבחין בגודל -- כך
    ששכן עם מרחק לא-אמין (למשל מרחק-ענק שנותר בקבצי כיול ישנים) לא
    "יחייה" בחזרה דרך אינטרפולציה."""
    bounds = size_bounds_for_distance(dist, frame_area)
    if bounds is None:
        return None
    min_area, max_area = bounds
    return {
        "dist_m": round(dist, 1),
        "min_area_px2": round(min_area, 1),
        "max_area_px2": round(max_area, 1),
    }


def _find_neighbor_cell(cells, row, col, rows, cols, frame_area,
                         search_radius=NEIGHBOR_SEARCH_RADIUS):
    """
    כשהתא הישיר הוא None: מחפש בזמן-אמת (בלי לגעת בקובץ הכיול, בלי
    לכייל מחדש) שכן תקין קרוב, ומחשב תא-זמני על סמך המרחק שלו.

    לוקח רק את השכנים ב**רמת-הקרבה הכי קטנה** שנמצאה (לא כל שכן בטווח
    search_radius בבת אחת) -- כדי לא להיסחף אחרי שכנים רחוקים יותר
    שעלולים להיות במרחק אמיתי שונה לגמרי (למשל כביש שנראה במורד,
    שבו המרחק האמיתי משתנה מהר גם בין תאים קרובים בפיקסלים).

    מחזיר None אם אין שום שכן תקין בטווח -- ואז הקוד הקורא (should_send_to_yolo,
    דרך _lookup_grid_cell) נופל לגיבוי-האזורים (regions) כרגיל.
    """
    candidates = []  # (מרחק-תאים, dist_m)
    for dr in range(-search_radius, search_radius + 1):
        for dc in range(-search_radius, search_radius + 1):
            if dr == 0 and dc == 0:
                continue
            r2, c2 = row + dr, col + dc
            if 0 <= r2 < rows and 0 <= c2 < cols:
                neighbor = cells[r2][c2]
                if _cell_is_reliable(neighbor):
                    cell_dist = (dr ** 2 + dc ** 2) ** 0.5
                    candidates.append((cell_dist, neighbor["dist_m"]))

    if not candidates:
        return None

    closest = min(c[0] for c in candidates)
    closest_ring = [dist_m for cell_dist, dist_m in candidates if abs(cell_dist - closest) < 1e-6]
    avg_dist = sum(closest_ring) / len(closest_ring)

    cell = _cell_from_distance(avg_dist, frame_area)
    if cell is not None:
        cell = dict(cell)
        cell["interpolated"] = True  # שקיפות: זה לא תא ישיר מהכיול, זה חושב בזמן-ריצה משכן
    return cell


def _lookup_grid_cell(x_mid, y_mid, calibration):
    """מוצא את התא המדויק (32x32 פיקסל) בטבלת הגודל העדינה, לפי מיקום
    התנועה. מחזיר את פרטי התא (dist_m, min_area_px2, max_area_px2), או
    None אם אין טבלה כזו בקובץ הכיול, שהמיקום מחוץ לגבולות הרשת, או
    שהתא הספציפי ריק (None) *וגם* אין שום שכן תקין קרוב שאפשר למלא ממנו
    בזמן-אמת (ראו _find_neighbor_cell)."""
    grid = calibration.get("size_grid")
    if not grid:
        return None
    cell_px = grid["cell_px"]
    row = int(y_mid // cell_px)
    col = int(x_mid // cell_px)
    if row < 0 or row >= grid["rows"] or col < 0 or col >= grid["cols"]:
        return None

    cell = grid["cells"][row][col]
    if _cell_is_reliable(cell):
        return cell

    # התא הישיר ריק (None) *או* לא-אמין (מרחק מחוץ לטווח / שטח 0 -- למשל
    # קבצי כיול ישנים שנשמרו לפני התיקון, עם מרחקי-ענק כמו 35015מ') --
    # מנסים למלא עכשיו לפי שכן קרוב, בלי לגעת בקובץ הכיול ובלי לכייל
    # מחדש (ראו _find_neighbor_cell לפרטים)
    image_size = calibration.get("image_size")
    if not image_size:
        return None
    frame_area = image_size["width"] * image_size["height"]
    return _find_neighbor_cell(grid["cells"], row, col, grid["rows"], grid["cols"], frame_area)


def _cell_is_reliable(cell):
    """תא נחשב אמין רק אם הוא קיים, המרחק שלו בטווח שבו אפשר להבחין
    בגודל, ויש לו שטח-מקסימום חיובי. זה מגן גם על קבצי כיול ישנים
    שנשמרו לפני התיקון (עם מרחקי-ענק ושטח 0), בלי צורך לכייל אותם מחדש."""
    if not cell:
        return False
    dist = cell.get("dist_m")
    if dist is None or dist < MIN_PLAUSIBLE_DISTANCE_M or dist > MAX_PLAUSIBLE_DISTANCE_M:
        return False
    if cell.get("max_area_px2", 0) <= 0:
        return False
    return True


# רצפת-רעש מוחלטת לרסיס-תנועה (יחסית לשטח הפריים). מתחת לזה -- רעש
# נקודתי. מעל לזה, גם אם הכיול דורש שטח-אדם-מלא גדול בהרבה -- שולחים
# ליולו: הפרש-פריימים על פועל מאחורי ברזל/רחוק מראה רק שבריר מהגוף.
MOTION_FRAGMENT_FLOOR_FRAC = 0.00012  # ~442px² ב-2560x1440, ~55px² ב-640x480
MOTION_FRAGMENT_FLOOR_MIN_PX2 = 100
# אם הכיול דורש מינימום גדול מחלק ניכר מהפריים -- הכיול עצמו לא אמין
# באזור הזה (ראינו: "excavation_pit_floor" עם near=3מ' על בור ענק →
# min≈24000px² שפסל פועלים אמיתיים). במקרה כזה לא סומכים על הסף.
UNRELIABLE_MIN_AREA_FRAC = 0.005  # 0.5% מהפריים


def _frame_area(calibration):
    size = calibration.get("image_size") or {}
    w, h = size.get("width"), size.get("height")
    if not w or not h:
        return None
    return int(w) * int(h)


def _motion_fragment_floor(calibration):
    fa = _frame_area(calibration)
    if fa is None:
        return MOTION_FRAGMENT_FLOOR_MIN_PX2
    return max(MOTION_FRAGMENT_FLOOR_MIN_PX2, int(fa * MOTION_FRAGMENT_FLOOR_FRAC))


def _is_top_osd_digit_residue(bbox, calibration):
    """
    רשת-ביטחון: שאריות ספרת-שניות בראש הפריים אחרי כשל חלקי של OSD.
    צר מאוד — רק פס עליון דק + שטח קטן + גובה קטן. לא תופס רכב רחוק.
    """
    x1, y1, x2, y2 = bbox
    bw, bh = abs(x2 - x1), abs(y2 - y1)
    area = bw * bh
    img = (calibration or {}).get("image_size") or {}
    fh = int(img.get("height") or img.get("h") or 0)
    if fh <= 0:
        fh = 480
    top_lim = max(10, int(0.035 * fh))  # ~17px ב־480
    return (
        y1 <= 2
        and y2 <= top_lim
        and bh <= 14
        and area <= 220
        and bw <= 40
    )


def _person_max_area_px2(dist_m):
    """שטח מקסימלי סביר לאדם במרחק נתון (בלי רכב/משאית)."""
    if dist_m is None or dist_m <= 0:
        return None
    return (FOCAL_PX * PERSON_HEIGHT_M[1] / dist_m) * (FOCAL_PX * PERSON_WIDTH_M[1] / dist_m)


FAR_DISTANCE_THRESHOLD_M = 15.0   # מעל זה -- "רחוק", ראו הסבר למטה
FAR_TOO_SMALL_HARD_FLOOR_RATIO = 0.05  # רצפה נמוכה בהרבה, ספציפית לרחוק

# למה סף שונה למרחקים-רחוקים בלבד: ראינו בפועל (כמה מצלמות שונות) ש-DA3
# נוטה להעריך-בחסר מרחקים גדולים (רקע-רחוק, גם ביום וגם בלילה) -- מכווץ
# אותם לטווח קרוב-מדי. זה מנפח את "הגודל הצפוי" באזורים האלה, וגורם
# לאובייקט-רחוק-אמיתי (שבאמת קטן בפיקסלים, כי הוא רחוק) להיראות "קטן
# מדי" ונדחה כרעש -- למרות שהוא תנועה אמיתית. הכיוון של הטעות תמיד
# אותו כיוון (מרחק-מוערך < מרחק-אמיתי), אז זו לא רק "עוד אי-דיוק סימטרי"
# -- זה הטיה שיטתית שדווקא באזורים-רחוקים דוחפת יותר-מדי דחיות-שווא.
# הרצפה הנמוכה-יותר (5%, כמו הערך המקורי לפני שהועלה ל-40-50%) חלה רק
# מעל FAR_DISTANCE_THRESHOLD_M -- קרוב (שם DA3 אמין יותר) ממשיך להשתמש
# ב-TOO_SMALL_HARD_FLOOR_RATIO הרגיל, בלי לוותר על הסינון-נגד-חתולים/
# ציפורים שבגללו הועלה הסף מלכתחילה.
#
# --- עדכון (חשוב!) -- למה זה לא הספיק לבד ---
# ראינו בפועל (סצנת-מדבר, נצנוץ-חום/סנוור-שמש): הרצפה-היחסית-לרחוק
# הקלה הזו (5%) גם נתנה למאות רסיסי-נצנוץ-זעירים (4-165px² על פריים
# 2560x1440) לעבור, כי היחס שלהם ביחס לצפי-הקטן-ממילא-במרחק-רחוק יוצא
# "גבוה" גם כשהם בעצם כלום. הפתרון: רצפה **מוחלטת** (לא יחסית), ראו
# _motion_fragment_floor למעלה -- מופעלת ב-should_send_to_yolo **לפני**
# חישוב המרחק/היחס בכלל, ועוצרת רסיסים זעירים-בפיקסלים-מוחלטים בלי
# קשר לכמה "מנופח" הצפי במרחק ההוא.


def _hard_floor_ratio_for_distance(dist_m):
    if dist_m is not None and dist_m >= FAR_DISTANCE_THRESHOLD_M:
        return FAR_TOO_SMALL_HARD_FLOOR_RATIO
    return TOO_SMALL_HARD_FLOOR_RATIO


def _too_small_verdict(blob_area, smallest_possible, stated_min, loc_desc, calibration, dist_m=None):
    """
    recall-first: תנועה שכבר במסכה נשלחת ליולו ברוב המקרים -- אבל אם היא
    קטנה בפער קיצוני (מתחת לרצפה-התלויה-במרחק, ראו _hard_floor_ratio_for_distance),
    זה כבר לא "אולי החמצנו קצה מוסתר" -- זה רעש מובהק (עלה/פיקסל בודד),
    ופוסלים ישירות במקום לבזבז קריאת-יולו. ניסוי (ראו tolerance_config.py).
    """
    ratio = _hard_floor_ratio_for_distance(dist_m)
    hard_floor = stated_min * ratio
    if blob_area < hard_floor:
        return False, (
            f"קטן בפער קיצוני ב{loc_desc} "
            f"(צפוי≥{stated_min:.0f}px², בפועל {blob_area:.0f}px², "
            f"מתחת ל-{ratio:.0%} מהמינימום) -- "
            f"רעש מובהק, לא נשלח ליולו"
        )
    return True, (
        f"קטן מהצפוי לאובייקט מלא ב{loc_desc} "
        f"(צפוי≥{stated_min:.0f}px², בפועל {blob_area:.0f}px²) -- "
        f"תנועה אמיתית בכל גודל נשלחת ליולו שיחליט"
    )


def _hollow_lighting_bigger(blob_area, person_max, loc_desc, motion_fill, large_tolerance):
    """
    בתוך מעטפת-רכב (משאית 12מ') כתם עלווה/תאורה באופק נראה "בטווח",
    אבל גדול מאדם + מילוי נמוך → BIGGER, לא PERSON/CAR.
    """
    if motion_fill is None or person_max is None:
        return None
    if motion_fill >= LOW_MOTION_FILL_FOR_BIGGER:
        return None
    if blob_area <= person_max * (1 + large_tolerance):
        return None
    return False, (
        f"גדול מדי -- ב{loc_desc}, שטח {blob_area:.0f}px² גדול משמעותית מאדם "
        f"(מקס' ~{person_max:.0f}px²) ומילוי תנועה נמוך ({motion_fill:.0%}) -- "
        f"כנראה שינוי תאורה/עלווה באופק, לא אדם/רכב מוצק"
    )


# מעל חלק ניכר מהפריים -- לא אובייקט בודד סביר (תאורה/מיזוג-יתר)
FRAME_AREA_BIGGER_FRAC = 0.35


def _too_large_verdict(blob_area, largest_possible, stated_max, loc_desc, motion_fill=None, frame_area=None):
    """
    מעל מעטפת אדם+רכב: כתם חלול/דליל → BIGGER; כתם מוצק (טרקטור) → שולחים.
    בלי מידע מילוי → BIGGER (בטוח יותר מול תאורה גלובלית).
    תיבה שתופסת חלק ענק מהפריים → תמיד BIGGER (לא "טרקטור").
    """
    if frame_area and blob_area > frame_area * FRAME_AREA_BIGGER_FRAC:
        return False, (
            f"גדול מדי -- ב{loc_desc}, שטח {blob_area:.0f}px² תופס "
            f">{blob_area / frame_area:.0%} מהפריים -- כנראה שינוי תאורה/מיזוג, לא אובייקט בודד"
        )
    solid = motion_fill is not None and motion_fill >= LOW_MOTION_FILL_FOR_BIGGER
    if solid:
        return True, (
            f"שטח גדול מהצפוי לאובייקט בודד ב{loc_desc} "
            f"(מקס' צפוי {stated_max:.0f}px², בפועל {blob_area:.0f}px²) אבל "
            f"מילוי תנועה גבוה ({motion_fill:.0%}) -- כנראה אובייקט קרוב/גדול -- "
            f"שולחים ליולו שיחליט"
        )
    return False, (
        f"גדול מדי -- ב{loc_desc}, שטח {blob_area:.0f}px² מעל המקסימום "
        f"האפשרי לאדם/רכב ({largest_possible:.0f}px²) -- כנראה שינוי תאורה/רעש"
    )


def should_send_to_yolo(bbox, calibration, small_tolerance=TOLERANCE_SMALL, large_tolerance=TOLERANCE_LARGE,
                         max_aspect_ratio=5.0, motion_fill=None):
    """
    בודק אם התנועה (bbox) בשטח שבכלל אפשרי לאדם/רכב **במיקום המדויק**
    שבו היא נמצאת (לא רק "איזה אזור כללי") -- וגם שהצורה שלה לא
    קיצונית-דקה (יחס גובה/רוחב סביר).

    motion_fill: אופציונלי, שיעור פיקסלי-תנועה בתוך ה-bbox (0..1).
    מילוי נמוך + שטח גדול מאדם → BIGGER (עלווה/תאורה באופק).

    מחזיר: (should_send: bool, reason: str)
    """
    x1, y1, x2, y2 = bbox
    x_mid, y_mid = (x1 + x2) / 2, (y1 + y2) / 2
    blob_w, blob_h = abs(x2 - x1), abs(y2 - y1)
    blob_area = blob_w * blob_h
    frame_area = _frame_area(calibration)

    # --- רצפת-הרסיס-המוחלטת הוסרה מכאן לבקשת המשתמשת ---
    # הייתה כאן בדיקה מוחלטת-בפיקסלים (לא יחסית-למרחק) שנועדה לתפוס
    # נצנוץ-חום/סנוור-שמש -- אבל אין לה דרך להבדיל בין "רעש קטן" ל-
    # "אובייקט-אמיתי-קטן-כי-הוא-רחוק" (במיוחד ברזולוציה גבוהה), ושתיהן
    # יכולות לצאת באותו מספר-פיקסלים. הפתרון עבר ל**רמת-הפריים**
    # (process_real_alerts.py, _suppress_scattered_far_detections) --
    # בודק אם הרבה זיהויים-רחוקים מפוזרים על שטח גדול מהפריים בבת-אחת
    # (דפוס שרכב בודד לעולם לא יכול ליצור), במקום לחסום כל תיבה-קטנה
    # לבד בלי הקשר לשאר הפריים.

    if frame_area and blob_area > frame_area * FRAME_AREA_BIGGER_FRAC:
        return False, (
            f"גדול מדי -- שטח {blob_area:.0f}px² תופס "
            f"{blob_area / frame_area:.0%} מהפריים -- כנראה שינוי תאורה/מיזוג, לא אובייקט בודד"
        )

    if _is_top_osd_digit_residue(bbox, calibration):
        return False, (
            f"שארית כיתוב/חותמת-זמן בראש הפריים "
            f"({blob_w:.0f}x{blob_h:.0f}px, y2={y2:.0f}) -- לא שולחים ליולו"
        )

    narrow_dim = min(blob_w, blob_h)
    aspect_ratio = max(blob_w, blob_h) / max(narrow_dim, 1e-6)
    # לא מספיק שהיחס גבוה -- אדם עומד במסדרון צר/בזווית-רחבה יכול להיראות
    # "מתוח" אנכית (יחס גבוה) בלי להיות כבל/מוט. ההבדל האמיתי בין אדם-גבוה
    # לכבל-דק הוא ה**רוחב המוחלט** (בפיקסלים) -- כבל/מוט צר תמיד, בלי קשר
    # לאורכו; אדם, גם דחוס בזווית, לא. לכן דוחים רק אם היחס גבוה **וגם**
    # הממד-הצר בעצמו קטן-בהחלט (תלוי-רזולוציה, לא ערך-קבוע-לכל-מצלמה).
    frame_short_dim = None
    img_size = calibration.get("image_size") or {}
    if img_size.get("width") and img_size.get("height"):
        frame_short_dim = min(int(img_size["width"]), int(img_size["height"]))
    thin_floor_px = max(
        NARROW_DIM_ABS_FLOOR_MIN_PX,
        int((frame_short_dim or 480) * NARROW_DIM_ABS_FLOOR_FRAC),
    )
    if aspect_ratio > max_aspect_ratio and narrow_dim <= thin_floor_px:
        return False, (f"צורה קיצונית-דקה/ארוכה (יחס {aspect_ratio:.1f}:1, {blob_w:.0f}x{blob_h:.0f}px, "
                        f"רוחב-צר {narrow_dim:.0f}px ≤ {thin_floor_px}px) -- "
                        f"אף אדם/רכב אמיתי לא נראה ככה, כנראה כבל/מוט/חוט שזז")

    cell = _lookup_grid_cell(x_mid, y_mid, calibration)
    if cell is not None:
        smallest_possible = cell["min_area_px2"] * (1 - small_tolerance)
        largest_possible = cell["max_area_px2"] * (1 + large_tolerance)
        person_max = _person_max_area_px2(cell.get("dist_m"))
        if cell.get("interpolated"):
            loc_desc = f"מיקום משוער לפי שכן קרוב (התא הישיר ריק; מרחק משוער {cell['dist_m']}מ')"
        else:
            loc_desc = f"מיקום מדויק (מרחק משוער {cell['dist_m']}מ')"

        if blob_area < smallest_possible:
            return _too_small_verdict(
                blob_area, smallest_possible, cell["min_area_px2"], loc_desc, calibration,
                dist_m=cell.get("dist_m"),
            )
        if blob_area > largest_possible:
            return _too_large_verdict(
                blob_area, largest_possible, cell["max_area_px2"], loc_desc,
                motion_fill, frame_area,
            )
        hollow = _hollow_lighting_bigger(
            blob_area, person_max, loc_desc, motion_fill, large_tolerance
        )
        if hollow is not None:
            return hollow
        return True, f"בטווח שטח הגיוני ב{loc_desc} -- שולחים ליולו"

    # גיבוי: התא הספציפי לא תקין (גם אחרי ניסיון מילוי-שכנים) -- נופלים
    # חזרה למערכת האזורים (רחבה יותר)
    region = find_region(x_mid, y_mid, calibration)
    if region is None:
        return True, "מחוץ לכל תא/אזור מכויל -- שולחים ליולו כדי לא לפספס"

    p_area = region["expected_person_area_px2_range"]
    v_area = region["expected_vehicle_area_px2_range"]
    stated_min = min(p_area["min"], v_area["min"])
    stated_max = max(p_area["max"], v_area["max"])
    smallest_possible = stated_min * (1 - small_tolerance)
    largest_possible = stated_max * (1 + large_tolerance)
    person_max = p_area["max"]
    loc_desc = f"אזור '{region['zone']}' (גיבוי, לא תא מדויק)"

    if blob_area < smallest_possible:
        # אזור (לא תא) -- אין dist_m יחיד; לוקחים את קצה-הרחוק של הטווח
        # (גישה זהירה, לצד recall-first: אם יש ספק, מתייחסים כאילו רחוק)
        region_far_dist = region.get("distance_range_m", {}).get("far")
        return _too_small_verdict(
            blob_area, smallest_possible, stated_min, loc_desc, calibration,
            dist_m=region_far_dist,
        )
    if blob_area > largest_possible:
        return _too_large_verdict(
            blob_area, largest_possible, stated_max, loc_desc, motion_fill, frame_area,
        )
    hollow = _hollow_lighting_bigger(
        blob_area, person_max, loc_desc, motion_fill, large_tolerance
    )
    if hollow is not None:
        return hollow

    return True, f"בטווח שטח הגיוני לאזור '{region['zone']}' (גיבוי) -- שולחים ליולו"


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("שימוש: python classify_motion.py calibration.json x1 y1 x2 y2")
        sys.exit(1)

    cal_path, x1, y1, x2, y2 = sys.argv[1:]
    calibration = load_calibration(cal_path)
    bbox = (float(x1), float(y1), float(x2), float(y2))

    send, reason = should_send_to_yolo(bbox, calibration)

    print(f"שלח ל-YOLO: {'כן' if send else 'לא'}")
    print(f"סיבה: {reason}")