"""
Step 2 — Extract frames from your training videos.

Usage:
    python training/extract_frames.py

This reads videos from training/videos/ and saves sampled frames
to training/frames/ at a rate of 1 frame per second.

You then label these frames with labelImg (see training/README.md).

Requirements: pip install opencv-python
"""
import cv2
import sys
import os
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
VIDEOS_DIR  = Path("training/videos")
FRAMES_DIR  = Path("training/frames")
SAMPLE_RATE = 1.0   # frames per second to extract (1.0 = 1 frame per second)
MIN_MOTION  = True  # skip near-duplicate frames using motion detection

# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_from_video(video_path: Path, prefix: str) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ✗ Cannot open {video_path}")
        return 0

    fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval   = max(1, int(fps / SAMPLE_RATE))
    saved      = 0
    frame_idx  = 0
    prev_gray  = None

    print(f"  Video: {video_path.name}  |  {fps:.1f}fps  |  {total} frames  |  sampling every {interval}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % interval == 0:
            if MIN_MOTION and prev_gray is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (21, 21), 0)
                diff = cv2.absdiff(prev_gray, gray)
                if diff.mean() < 2.0:
                    frame_idx += 1
                    continue
                prev_gray = gray
            elif prev_gray is None:
                prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

            out_name = FRAMES_DIR / f"{prefix}_{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1

        frame_idx += 1

    cap.release()
    return saved


def main():
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    videos = list(VIDEOS_DIR.glob("**/*.mp4")) + \
             list(VIDEOS_DIR.glob("**/*.avi")) + \
             list(VIDEOS_DIR.glob("**/*.mov")) + \
             list(VIDEOS_DIR.glob("**/*.mkv"))

    if not videos:
        print(f"\n⚠  No videos found in {VIDEOS_DIR}/")
        print("  Please record and place your videos there. See training/README.md")
        print("\n  Expected files:")
        print("    training/videos/adults.mp4")
        print("    training/videos/children.mp4")
        print("    training/videos/mixed.mp4  (optional)")
        sys.exit(1)

    print(f"\nExtracting frames → {FRAMES_DIR}/\n")
    total_saved = 0
    for v in sorted(videos):
        prefix = v.stem.replace(" ", "_")
        n = extract_from_video(v, prefix)
        print(f"  → {n} frames saved from {v.name}\n")
        total_saved += n

    print(f"✓ Done — {total_saved} frames total in {FRAMES_DIR}/")
    print(f"\nNext step: label these frames with labelImg")
    print(f"  pip install labelImg")
    print(f"  labelImg {FRAMES_DIR} {Path('training/labels')}")


if __name__ == "__main__":
    main()
