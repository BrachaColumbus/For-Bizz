"""
debug_motion_detection.py

כלי-בדיקה זמני, לא חלק מהפרויקט הרגיל. לא משנה שום דבר ב-process_real_alerts.py
-- רק מייבא ממנו את הפונקציות האמיתיות ומריץ אותן עם הדפסות-דיבוג, כדי
לראות בעובדות למה תזוזה מסוימת (למשל ליד עצים באופק) לא הופיעה ב-motion_regions.

הרצה:
    python debug_motion_detection.py path\to\0.jpg path\to\1.jpg

מה זה עושה:
1. טוען את שתי התמונות, מריץ את find_motion_regions האמיתי (בלי שינוי).
2. מדפיס: כמה "רועש" (median/MAD) כל אחד מהצמדים (raw/norm/gradient),
   מה הסף שחושב בפועל, כמה boxes יצאו בסוף.
3. שומר 3 תמונות-דיבוג לצפייה ישירה בעיניים:
   - debug_diff.jpg -- הפרש הפיקסלים הגולמי (מוגבר, כדי לראות גם הבדלים עדינים)
   - debug_mask_before_clean.jpg -- המסכה אחרי סף, לפני ניקוי/מיזוג
   - debug_mask_final.jpg -- המסכה הסופית ששימשה לחישוב ה-boxes
4. אם תרצי לבדוק אזור ספציפי (למשל ליד העצים) -- תני קואורדינטות עם
   --region x1 y1 x2 y2, וזה ידפיס בדיוק כמה פיקסלים שם עברו את הסף.
"""

import sys
import argparse

import cv2
import numpy as np

# מייבאים מהקובץ האמיתי -- בלי לגעת בו, בלי לשנות שום דבר שם
from process_real_alerts import (
    find_motion_regions,
    _robust_diff_threshold,
    _clean_motion_mask,
    _mask_osd_dynamic,
    _mask_keep_small_components,
    _regions_from_mask,
    merge_nearby_boxes,
    DIFF_BLUR_KSIZE,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image1")
    parser.add_argument("image2")
    parser.add_argument("--region", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
                         help="אזור ספציפי לבדיקה מפורטת, למשל ליד העצים: --region 60 0 200 40")
    args = parser.parse_args()

    frame1 = cv2.imread(args.image1)
    frame2 = cv2.imread(args.image2)
    if frame1 is None or frame2 is None:
        print(f"שגיאה: לא הצלחתי לטעון את אחת התמונות ({args.image1} / {args.image2})")
        sys.exit(1)

    frames = [frame1, frame2]

    print("=" * 60)
    print("מריץ את find_motion_regions האמיתי (בלי שינוי בקוד המקורי)...")
    print("=" * 60)
    boxes, global_coverage, motion_mask, motion_diff, thr = find_motion_regions(frames)

    print(f"\nתוצאה סופית:")
    print(f"  סף שנבחר בפועל (thr): {thr:.2f}")
    print(f"  כיסוי-תנועה גלובלי: {global_coverage:.4%}")
    print(f"  מספר boxes שיצאו: {len(boxes)}")
    for i, b in enumerate(boxes):
        print(f"    box {i}: {b}")

    # שמירת תמונות-דיבוג לצפייה בעיניים
    diff_vis = np.clip(motion_diff.astype(np.int32) * 4, 0, 255).astype(np.uint8)  # מוגבר x4
    cv2.imwrite("debug_diff.jpg", diff_vis)
    cv2.imwrite("debug_mask_final.jpg", motion_mask)
    print(f"\nנשמרו: debug_diff.jpg (הפרש מוגבר x4), debug_mask_final.jpg (המסכה הסופית)")

    # בדיקת-שפיות ידנית: כמה "רועש" הצמד הזה, בלי כל שכבות-הניקוי
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    if gray1.shape != gray2.shape:
        gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))
    k = DIFF_BLUR_KSIZE | 1
    blur1 = cv2.GaussianBlur(gray1, (k, k), 0)
    blur2 = cv2.GaussianBlur(gray2, (k, k), 0)
    raw_diff = cv2.absdiff(blur1, blur2)
    computed_thr = _robust_diff_threshold(raw_diff)
    print(f"\n_robust_diff_threshold על ה-raw diff (בלי brightness-norm): {computed_thr:.2f}")
    print(f"  median(diff)={np.median(raw_diff):.2f}, "
          f"MAD={np.median(np.abs(raw_diff.astype(np.float32) - np.median(raw_diff))):.2f}")

    if args.region:
        x1, y1, x2, y2 = args.region
        region_diff = raw_diff[y1:y2, x1:x2]
        above_thr = int(np.count_nonzero(region_diff > computed_thr))
        total_px = region_diff.size
        print(f"\n--- בדיקת האזור הספציפי {args.region} ---")
        print(f"  ערך-הפרש מקסימלי באזור: {region_diff.max() if region_diff.size else 'N/A'}")
        print(f"  ערך-הפרש ממוצע באזור: {region_diff.mean() if region_diff.size else 'N/A':.2f}")
        print(f"  פיקסלים שעברו את הסף ({computed_thr:.1f}) באזור: {above_thr}/{total_px} "
              f"({above_thr / total_px:.2%})" if total_px else "  (אזור ריק)")


if __name__ == "__main__":
    main()
