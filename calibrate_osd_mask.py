"""
calibrate_osd_mask.py

--- גרסה שלישית: זיהוי-צורה + יציבות-מיקום, לא הפרשי-תנועה ---

שתי הגרסאות הקודמות (AND, ואז הצבעת-רוב על הפרשי-פיקסלים בין פריימים)
התבססו על ההנחה "מה שמשתנה כמעט תמיד = כיתוב". זה נשבר בדיוק כשהסצנה
עצמה עמוסת-תנועה אמיתית (כביש, חצר פעילה) -- ראינו בפועל מסכה שכיסתה
כמעט את כל הפריים על מצלמה כזו.

הגישה כאן שונה לגמרי, ומורכבת משני שלבים בלתי-תלויים:

שלב 1 -- זיהוי-צורה (על **כל תמונה בנפרד**, בלי שום הפרש בין פריימים):
מחפשים אזורים שנראים **מבנית** כמו טקסט-חד-גופן -- ניגודיות גבוהה מול
הרקע המקומי, יחס-רוחב/גובה גדול (שורה ארוכה ודקה, לא ריבוע), ומילוי-דיו
בטווח סביר (לא מלבן שחור/לבן מלא, אלה אותיות עם רווחים ביניהן). זה
עובד גם בסצנה עמוסה -- כי הוא לא מסתכל על תנועה בכלל, רק על צורה
בתוך פריים בודד.

שלב 2 -- בדיקת-יציבות-מיקום (על פני **כמה** תמונות, רחוקות בזמן):
הבעיה עם שלב 1 לבד: הוא לא יכול להבדיל בין כיתוב-המצלמה הקבוע לבין
כיתוב-אמיתי-בסצנה (חולצה עם כתובת, שלט, לוחית-רישוי) -- מבנית הם
נראים אותו דבר. הפתרון: מועמד-טקסט נשמר **רק** אם הוא מופיע **באותו
מיקום פיקסלים בדיוק** (בטווח-סבילות קטן) ברוב הפריימים שנבדקו. חולצה
עם כיתוב תופיע לכל היותר בפריים אחד-שניים מתוך 6-8 (האדם זז/עבר) --
לא תיחשב "יציבה". חותמת-המצלמה תופיע בכולם, באותו מקום.

זה נותן אמינות משני הכיוונים בו-זמנית: הצורה פותרת את בעיית-הסצנה-
העמוסה (לא תלויה בתנועה), והיציבות-לאורך-זמן פותרת את בעיית-הכיתוב-
המזדמן (לא תלויה בצורה בלבד).

הסתייגות אחת אמיתית שנשארת (ראו שיחה): שלט-קבוע-אמיתי בסצנה (למשל
"Camera 12" מודבק על קיר, לא overlay) יעבור גם הוא את שני התנאים --
מקרה-קצה נדיר, לא נפתר לגמרי בגישה הזו.

הרצה עצמאית (לבדיקה):
    python calibrate_osd_mask.py frame1.jpg frame2.jpg ... frame6.jpg CAMERA_ID
"""

import os
import sys

import cv2
import numpy as np

OSD_MASKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "osd_masks")
MIN_FRAMES_FOR_CALIBRATION = 6   # צריך כמה פריימים רחוקים-בזמן כדי שבדיקת-
                                   # היציבות תהיה בעלת משמעות (לא רק "מזל").

# --- שלב 1: זיהוי-צורה של טקסט בפריים בודד ---
TEXT_BRIGHT_THRESHOLD = 190      # פיקסל "דיו-בהיר" (טקסט לבן/צהוב שרוף)
TEXT_DARK_THRESHOLD = 70         # פיקסל "דיו-כהה" (טקסט כהה על רקע בהיר)
TEXT_MIN_ASPECT = 2.5            # שורת-טקסט רחבה בהרבה מגובהה, לא ריבועית
TEXT_MIN_HEIGHT_FRAC = 0.012     # גובה-מינימום יחסי לגובה-הפריים
TEXT_MAX_HEIGHT_FRAC = 0.09      # גובה-מקסימום -- שורת-טקסט, לא אזור-גדול
TEXT_MIN_WIDTH_FRAC = 0.03       # רוחב-מינימום (למשל "02" קצר מדי)
TEXT_MAX_WIDTH_FRAC = 0.95
TEXT_MIN_FILL_RATIO = 0.08       # מתחת לזה -- כמעט ריק, לא טקסט
TEXT_MAX_FILL_RATIO = 0.75       # מעל לזה -- מלבן מלא/רקע אחיד, לא אותיות-עם-רווחים
MORPH_CLOSE_WIDTH_FRAC = 0.03    # רוחב-קרנל לחיבור אותיות סמוכות לשורה אחת

# --- שלב 2: יציבות-מיקום על פני כמה פריימים ---
STABLE_POSITION_TOLERANCE_PX = 6   # כמה פיקסלים סטייה מותרת באותו "מועמד"
STABLE_WIDTH_HEIGHT_TOLERANCE_PX = 10
STABLE_MIN_FRAME_FRACTION = 0.7     # חייב להופיע בלפחות 70% מהפריימים באותו מיקום בערך
FINAL_PAD_PX = 3                    # ריפוד קטן סביב האזור היציב הסופי
OSD_MAX_TOTAL_COVERAGE_FRAC = 0.20  # רשת-ביטחון אחרונה: אם יצא יותר מדי, לא סומכים


def _find_text_like_components(gray):
    """
    שלב 1: מוצא בתמונה בודדת (גווני-אפור) את כל האזורים שנראים מבנית
    כמו שורת-טקסט -- בלי שום קשר לתנועה/הפרש בין פריימים.
    """
    h, w = gray.shape
    kernel_w = max(9, int(w * MORPH_CLOSE_WIDTH_FRAC))
    candidates = []

    for ink in (
        (gray >= TEXT_BRIGHT_THRESHOLD).astype(np.uint8) * 255,
        (gray <= TEXT_DARK_THRESHOLD).astype(np.uint8) * 255,
    ):
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, kernel_w), np.uint8))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        for label in range(1, num_labels):
            x, y, cw, ch, area = stats[label]
            if ch <= 0 or cw <= 0:
                continue
            aspect = cw / ch
            if aspect < TEXT_MIN_ASPECT:
                continue
            if not (h * TEXT_MIN_HEIGHT_FRAC <= ch <= h * TEXT_MAX_HEIGHT_FRAC):
                continue
            if not (w * TEXT_MIN_WIDTH_FRAC <= cw <= w * TEXT_MAX_WIDTH_FRAC):
                continue
            box_ink = ink[y:y + ch, x:x + cw]
            fill = float(np.count_nonzero(box_ink)) / max(cw * ch, 1)
            if not (TEXT_MIN_FILL_RATIO <= fill <= TEXT_MAX_FILL_RATIO):
                continue
            candidates.append((x, y, cw, ch))
    return candidates


def _cluster_stable_regions(per_frame_candidates, num_frames,
                             pos_tol=STABLE_POSITION_TOLERANCE_PX,
                             size_tol=STABLE_WIDTH_HEIGHT_TOLERANCE_PX,
                             min_frame_fraction=STABLE_MIN_FRAME_FRACTION):
    """
    שלב 2: מקבל רשימת-מועמדים לכל פריים בנפרד, ומחזיר רק אזורים שחוזרים
    **באותו מיקום בערך** בלפחות min_frame_fraction מהפריימים -- זה מה
    שמסנן טקסט-מזדמן (חולצה שעברה בפריים אחד) ומשאיר רק כיתוב-קבוע.
    """
    flat = [(fi, box) for fi, boxes in enumerate(per_frame_candidates) for box in boxes]
    used = [False] * len(flat)
    stable = []

    for i in range(len(flat)):
        if used[i]:
            continue
        fi0, (x0, y0, w0, h0) = flat[i]
        group = [flat[i]]
        used[i] = True
        for j in range(i + 1, len(flat)):
            if used[j]:
                continue
            fj, (x1, y1, w1, h1) = flat[j]
            if fj == fi0:
                continue  # לא סופרים שני מועמדים מאותו פריים כתמיכה כפולה
            if (abs(x0 - x1) <= pos_tol and abs(y0 - y1) <= pos_tol
                    and abs(w0 - w1) <= size_tol and abs(h0 - h1) <= size_tol):
                group.append((fj, (x1, y1, w1, h1)))
                used[j] = True

        frames_hit = len(set(fi for fi, _ in group))
        if frames_hit / num_frames >= min_frame_fraction:
            xs1 = [b[0] for _, b in group]
            ys1 = [b[1] for _, b in group]
            xs2 = [b[0] + b[2] for _, b in group]
            ys2 = [b[1] + b[3] for _, b in group]
            stable.append((min(xs1), min(ys1), max(xs2), max(ys2)))  # x1,y1,x2,y2

    return stable


def build_osd_mask_from_frames(frame_paths):
    """
    frame_paths: 6+ נתיבים לתמונות מאותה מצלמה, מזמנים שונים ורחוקים
    (חשוב עדיין -- לא בשביל הפרשי-פיקסלים כמו בגרסה הקודמת, אלא כדי
    שבדיקת-היציבות תהיה משמעותית: טקסט-מזדמן לא יחזור על עצמו בכמה
    זמנים לא-קשורים).

    מחזיר: מסכה בינארית (uint8, 0/255) -- 255 = "כאן יש חותמת-זמן קבועה,
    למחוק תמיד", 0 = "אזור רגיל". אם לא נמצא אזור-יציב אמין, או שהתוצאה
    גדולה מדי מכדי לסמוך עליה -- מחזיר None.
    """
    frames = [cv2.imread(p) for p in frame_paths]
    frames = [f for f in frames if f is not None]
    if len(frames) < MIN_FRAMES_FOR_CALIBRATION:
        raise ValueError(
            f"נדרשות לפחות {MIN_FRAMES_FOR_CALIBRATION} תמונות תקינות, "
            f"התקבלו {len(frames)}."
        )

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    shape0 = grays[0].shape
    grays = [g if g.shape == shape0 else cv2.resize(g, (shape0[1], shape0[0])) for g in grays]

    per_frame_candidates = [_find_text_like_components(g) for g in grays]
    stable_regions = _cluster_stable_regions(per_frame_candidates, len(grays))

    if not stable_regions:
        return None

    h, w = shape0
    mask = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in stable_regions:
        px1 = max(0, x1 - FINAL_PAD_PX)
        py1 = max(0, y1 - FINAL_PAD_PX)
        px2 = min(w, x2 + FINAL_PAD_PX)
        py2 = min(h, y2 + FINAL_PAD_PX)
        mask[py1:py2, px1:px2] = 255

    coverage = float(np.count_nonzero(mask)) / mask.size
    if coverage > OSD_MAX_TOTAL_COVERAGE_FRAC:
        return None

    return mask


def osd_mask_path(camera_id):
    return os.path.join(OSD_MASKS_DIR, f"{camera_id}.png")


def load_cached_osd_mask(camera_id):
    """מחזיר את המסכה השמורה למצלמה הזו, או None אם עוד אין כיול."""
    path = osd_mask_path(camera_id)
    if not os.path.exists(path):
        return None
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return mask


def save_osd_mask(camera_id, mask):
    os.makedirs(OSD_MASKS_DIR, exist_ok=True)
    cv2.imwrite(osd_mask_path(camera_id), mask)


UNRELIABLE_MARKER_SUFFIX = ".unreliable"  # מסמן "כבר ניסינו, נכשל -- אל תנסה שוב בכל קריאה"


def _unreliable_marker_path(camera_id):
    return osd_mask_path(camera_id) + UNRELIABLE_MARKER_SUFFIX


def ensure_osd_mask(camera_id, frame_paths_pool):
    """
    אם כבר יש מסכה שמורה למצלמה הזו - מחזירים אותה כמות שהיא (לא בונים
    מחדש בכל פעם). אם כבר סומן שהמצלמה "לא-אמינה" (לא נמצא אזור-יציב) -
    לא מנסים שוב בכל קריאה, נופלים ישר להיוריסטיקה הישנה. אחרת, אם יש
    מספיק תמונות-שונות-בזמן במאגר שסופק - בונים כיול חדש. אם התוצאה
    None - שומרים סימון ומחזירים None. אם אין מספיק תמונות - מחזירים
    None בלי סימון (עוד לא ניסינו בכלל, אולי יהיה מספיק בהמשך).
    """
    cached = load_cached_osd_mask(camera_id)
    if cached is not None:
        return cached
    if os.path.exists(_unreliable_marker_path(camera_id)):
        return None
    if len(frame_paths_pool) < MIN_FRAMES_FOR_CALIBRATION:
        return None
    mask = build_osd_mask_from_frames(frame_paths_pool)
    if mask is None:
        os.makedirs(OSD_MASKS_DIR, exist_ok=True)
        with open(_unreliable_marker_path(camera_id), "w") as f:
            f.write("build_osd_mask_from_frames returned None -- no stable text region found")
        return None
    save_osd_mask(camera_id, mask)
    return mask


if __name__ == "__main__":
    if len(sys.argv) < MIN_FRAMES_FOR_CALIBRATION + 2:
        print(f"שימוש: python calibrate_osd_mask.py frame1.jpg frame2.jpg ... "
              f"(לפחות {MIN_FRAMES_FOR_CALIBRATION} תמונות) CAMERA_ID")
        sys.exit(1)
    *frame_paths, camera_id = sys.argv[1:]
    mask = build_osd_mask_from_frames(frame_paths)
    if mask is None:
        print("לא נמצא אזור-טקסט יציב אמין למצלמה הזו. לא נשמרה מסכה.")
        sys.exit(1)
    save_osd_mask(camera_id, mask)
    print(f"נשמר: {osd_mask_path(camera_id)}")
    print(f"פיקסלים שסומנו כחותמת-זמן קבועה: {int(np.count_nonzero(mask))}")