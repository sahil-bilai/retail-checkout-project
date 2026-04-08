"""
Dataset Setup Script.

Downloads and prepares the Mall Dataset for use with the
Retail Checkout Analytics pipeline.

The Mall Dataset:
    Chen, K., Loy, C.C., Gong, S., Xiang, T. (2012).
    Feature Mining for Localised Crowd Counting.
    BMVC 2012.

    - Surveillance camera footage from a shopping mall
    - 2000 frames at 640x480 resolution
    - Ground truth annotations for crowd counting
    - Suitable for queue/crowd analysis research

Usage:
    python setup_data.py
    python setup_data.py --output data/
"""

import argparse
import os
import sys
import urllib.request
import zipfile
import shutil


# Mall Dataset hosted mirrors (academic use)
MALL_DATASET_URLS = [
    "https://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip",
]

# Alternative: use a pre-recorded checkout video from a public source
FALLBACK_INFO = """
If the automatic download fails, you can manually set up data:

Option 1 — Mall Dataset:
    1. Download from: https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html
    2. Extract the .zip to the data/ directory
    3. Ensure data/mall_dataset/frames/ contains the PNG frames

Option 2 — Use your own video:
    1. Place your video file in the data/ directory
    2. Run: python main.py --video data/your_video.mp4 --select-roi

Option 3 — Convert frames to video (if you downloaded Mall Dataset frames):
    Run this script with --convert-frames after placing frames in data/mall_dataset/frames/
"""


def download_file(url, dest_path):
    """Download a file with progress reporting."""
    print(f"Downloading from: {url}")
    print(f"Saving to: {dest_path}")

    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb_down = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(f"\r  {pct:.1f}% ({mb_down:.1f}/{mb_total:.1f} MB)")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=progress_hook)
        print()  # Newline after progress
        return True
    except Exception as e:
        print(f"\n  Download failed: {e}")
        return False


def convert_frames_to_video(frames_dir, output_path, fps=2.0):
    """
    Convert a directory of numbered PNG frames into a video file.

    The Mall Dataset provides frames as seq_XXXXXX.jpg files.
    """
    import cv2
    import glob

    # Find frames
    patterns = ["*.jpg", "*.png", "*.jpeg"]
    frame_files = []
    for pat in patterns:
        frame_files.extend(glob.glob(os.path.join(frames_dir, pat)))

    frame_files.sort()

    if not frame_files:
        print(f"No image frames found in {frames_dir}")
        return False

    print(f"Found {len(frame_files)} frames in {frames_dir}")

    # Read first frame for dimensions
    first = cv2.imread(frame_files[0])
    if first is None:
        print("Cannot read first frame.")
        return False

    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    print(f"Creating video: {output_path} ({w}x{h} @ {fps} FPS)")
    for i, fpath in enumerate(frame_files):
        frame = cv2.imread(fpath)
        if frame is not None:
            writer.write(frame)
        if (i + 1) % 200 == 0:
            print(f"  Processed {i + 1}/{len(frame_files)} frames")

    writer.release()
    print(f"Video created: {output_path} ({len(frame_files)} frames, "
          f"{len(frame_files)/fps:.1f}s)")
    return True


def create_sample_video(output_path, num_frames=300, fps=15.0):
    """
    Create a synthetic sample video with moving 'people' for testing.

    This generates a simple overhead-view simulation with colored
    rectangles moving through a defined region, allowing the full
    pipeline to be tested without real footage.
    """
    import cv2
    import numpy as np

    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Simulate people as moving rectangles
    np.random.seed(42)
    num_people = 8

    class SimPerson:
        def __init__(self, pid):
            self.id = pid
            self.reset()

        def reset(self):
            # Start from left or right edge
            side = np.random.choice(['left', 'right', 'top'])
            if side == 'left':
                self.x = np.random.randint(-50, 0)
                self.y = np.random.randint(100, height - 100)
                self.vx = np.random.uniform(0.5, 2.0)
                self.vy = np.random.uniform(-0.3, 0.3)
            elif side == 'right':
                self.x = np.random.randint(width, width + 50)
                self.y = np.random.randint(100, height - 100)
                self.vx = np.random.uniform(-2.0, -0.5)
                self.vy = np.random.uniform(-0.3, 0.3)
            else:
                self.x = np.random.randint(100, width - 100)
                self.y = np.random.randint(-50, 0)
                self.vx = np.random.uniform(-0.3, 0.3)
                self.vy = np.random.uniform(0.5, 2.0)

            self.w = np.random.randint(30, 50)
            self.h = np.random.randint(60, 100)
            self.color = tuple(int(c) for c in np.random.randint(80, 220, 3))

            # Some people will pause in the queue area
            self.will_queue = np.random.random() < 0.6
            self.queue_timer = 0
            self.queue_duration = np.random.randint(30, 120)
            self.queuing = False

        def update(self):
            # Check if in queue zone (center area)
            in_queue_zone = (150 < self.x < 490 and 200 < self.y < 400)

            if self.will_queue and in_queue_zone and not self.queuing:
                self.queuing = True
                self.queue_timer = 0

            if self.queuing:
                self.queue_timer += 1
                # Slow down while queuing
                self.x += self.vx * 0.05
                self.y += self.vy * 0.05
                if self.queue_timer > self.queue_duration:
                    self.queuing = False
                    self.vx = np.random.uniform(1.0, 2.5)
            else:
                self.x += self.vx
                self.y += self.vy

            # Reset if out of bounds
            if (self.x > width + 100 or self.x < -100 or
                    self.y > height + 100 or self.y < -100):
                self.reset()

        def draw(self, frame):
            x1 = max(0, int(self.x - self.w / 2))
            y1 = max(0, int(self.y - self.h / 2))
            x2 = min(width, int(self.x + self.w / 2))
            y2 = min(height, int(self.y + self.h / 2))
            if x2 > x1 and y2 > y1:
                cv2.rectangle(frame, (x1, y1), (x2, y2), self.color, -1)
                # Head circle
                head_y = max(0, y1 - 10)
                cv2.circle(frame, (int(self.x), head_y), 12, self.color, -1)

    people = [SimPerson(i) for i in range(num_people)]

    # Queue zone (ROI) coordinates
    roi_pts = np.array([[100, 200], [540, 200], [540, 460], [100, 460]])

    print(f"Creating synthetic test video: {output_path}")
    print(f"  {num_frames} frames, {width}x{height} @ {fps} FPS")

    for frame_idx in range(num_frames):
        # Background — simulate store floor
        frame = np.full((height, width, 3), (200, 195, 185), dtype=np.uint8)

        # Draw floor tiles
        for tx in range(0, width, 80):
            cv2.line(frame, (tx, 0), (tx, height), (180, 175, 165), 1)
        for ty in range(0, height, 80):
            cv2.line(frame, (0, ty), (width, ty), (180, 175, 165), 1)

        # Draw checkout counter (top area)
        cv2.rectangle(frame, (80, 160), (560, 195), (100, 80, 60), -1)
        cv2.putText(frame, "CHECKOUT", (230, 185),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw ROI zone indicator (subtle)
        overlay = frame.copy()
        cv2.rectangle(overlay, (100, 200), (540, 460), (200, 255, 200), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # Update and draw people
        for person in people:
            person.update()
            person.draw(frame)

        writer.write(frame)

    writer.release()
    print(f"Synthetic video created: {output_path} "
          f"({num_frames} frames, {num_frames/fps:.1f}s)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Setup dataset for Retail Checkout Analytics")
    parser.add_argument("--output", type=str, default="data",
                        help="Output directory for data files")
    parser.add_argument("--convert-frames", action="store_true",
                        help="Convert Mall Dataset frames to video")
    parser.add_argument("--frames-dir", type=str, default=None,
                        help="Directory with Mall Dataset frames")
    parser.add_argument("--synthetic", action="store_true",
                        help="Create a synthetic test video")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="FPS for converted/synthetic video")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.synthetic:
        output_path = os.path.join(args.output, "synthetic_checkout.avi")
        create_sample_video(output_path, num_frames=450, fps=15.0)
        print(f"\nTo run the pipeline:")
        print(f"  python main.py --video {output_path}")
        return

    if args.convert_frames:
        frames_dir = args.frames_dir
        if frames_dir is None:
            # Try common locations
            candidates = [
                os.path.join(args.output, "mall_dataset", "frames"),
                os.path.join(args.output, "frames"),
                "mall_dataset/frames",
            ]
            for c in candidates:
                if os.path.isdir(c):
                    frames_dir = c
                    break

        if frames_dir is None or not os.path.isdir(frames_dir):
            print("Cannot find frames directory.")
            print("Specify with --frames-dir <path>")
            sys.exit(1)

        output_path = os.path.join(args.output, "mall_video.avi")
        convert_frames_to_video(frames_dir, output_path, fps=args.fps)
        print(f"\nTo run the pipeline:")
        print(f"  python main.py --video {output_path}")
        return

    # Try to download Mall Dataset
    print("=" * 50)
    print("Retail Checkout Analytics — Data Setup")
    print("=" * 50)
    print()

    zip_path = os.path.join(args.output, "mall_dataset.zip")
    success = False

    for url in MALL_DATASET_URLS:
        if download_file(url, zip_path):
            success = True
            break

    if success and os.path.exists(zip_path):
        print("Extracting dataset...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(args.output)
            print("Dataset extracted.")

            # Find frames directory
            frames_dir = None
            for root, dirs, files in os.walk(args.output):
                jpg_files = [f for f in files if f.endswith(('.jpg', '.png'))]
                if len(jpg_files) > 100:
                    frames_dir = root
                    break

            if frames_dir:
                output_path = os.path.join(args.output, "mall_video.avi")
                convert_frames_to_video(frames_dir, output_path, fps=args.fps)
                print(f"\nSetup complete! Run the pipeline with:")
                print(f"  python main.py --video {output_path}")
            else:
                print("Frames directory not found in extracted data.")
                print("Try: python setup_data.py --convert-frames --frames-dir <path>")

            # Clean up zip
            os.remove(zip_path)

        except zipfile.BadZipFile:
            print("Downloaded file is not a valid zip.")
            os.remove(zip_path)
            success = False

    if not success:
        print("\nAutomatic download failed.")
        print(FALLBACK_INFO)
        print("\nAlternatively, create a synthetic test video:")
        print("  python setup_data.py --synthetic")
        print("\nThen run:")
        print("  python main.py --video data/synthetic_checkout.avi")


if __name__ == "__main__":
    main()
