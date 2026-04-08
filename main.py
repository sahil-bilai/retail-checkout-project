"""
Retail Checkout Analytics — Main Pipeline

Processes a video through detection, tracking, ROI-based queue analysis,
wait-time estimation, and trend analysis.

Usage:
    python main.py --video data/mall_video.avi
    python main.py --video data/mall_video.avi --config config.yaml
    python main.py --video data/mall_video.avi --select-roi
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
from tqdm import tqdm

from src.detector import PersonDetector
from src.tracker import SORTTracker
from src.roi import ROIManager
from src.queue_analyzer import QueueAnalyzer
from src.visualizer import Visualizer
from src.utils import load_config, get_video_info, format_time


def parse_args():
    parser = argparse.ArgumentParser(
        description="Retail Checkout Analytics: Queue Estimation & Wait-Time Prediction"
    )
    parser.add_argument("--video", type=str, default=None,
                        help="Path to input video file")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to configuration YAML")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (overrides config)")
    parser.add_argument("--select-roi", action="store_true",
                        help="Interactively select the ROI on the first frame")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable live display window")
    parser.add_argument("--no-save-video", action="store_true",
                        help="Skip saving the annotated output video")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    # Determine video path
    video_path = args.video or config.get("video_path")
    if video_path is None or not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        print("Run 'python setup_data.py' to download sample data, or")
        print("specify a video with --video <path>")
        sys.exit(1)

    # Video info
    vid_info = get_video_info(video_path)
    fps = vid_info["fps"]
    total_frames = vid_info["total_frames"]
    width, height = vid_info["width"], vid_info["height"]
    print(f"Video: {video_path}")
    print(f"  Resolution: {width}x{height}, FPS: {fps:.1f}, "
          f"Duration: {format_time(vid_info['duration'])}, "
          f"Frames: {total_frames}")

    # Output directory
    output_dir = args.output or config["output"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # ---- Initialize components ----

    # 1. Person Detector
    det_cfg = config["detector"]
    detector = PersonDetector(
        model_name=det_cfg["model"],
        confidence=det_cfg["confidence"],
        iou_threshold=det_cfg["iou_threshold"],
        device=det_cfg.get("device", "")
    )
    print(f"Detector: YOLOv8 ({det_cfg['model']}), "
          f"conf={det_cfg['confidence']}")

    # 2. SORT Tracker
    trk_cfg = config["tracker"]
    tracker = SORTTracker(
        max_age=trk_cfg["max_age"],
        min_hits=trk_cfg["min_hits"],
        iou_threshold=trk_cfg["iou_threshold"]
    )
    print(f"Tracker: SORT (max_age={trk_cfg['max_age']}, "
          f"min_hits={trk_cfg['min_hits']})")

    # 3. ROI Manager
    roi_manager = ROIManager()
    cap = cv2.VideoCapture(video_path)

    if args.select_roi:
        ret, first_frame = cap.read()
        if ret:
            print("Select ROI interactively...")
            success = roi_manager.select_roi_interactive(first_frame)
            if not success:
                print("ROI selection cancelled. Using config ROI.")
                roi_cfg = config.get("roi", {})
                if roi_cfg and roi_cfg.get("vertices"):
                    roi_manager.set_roi(roi_cfg["vertices"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    else:
        roi_cfg = config.get("roi", {})
        if roi_cfg and roi_cfg.get("vertices"):
            roi_manager.set_roi(roi_cfg["vertices"])
            print(f"ROI loaded from config: {len(roi_cfg['vertices'])} vertices")
        else:
            print("Warning: No ROI defined. The entire frame will be used.")
            roi_manager.set_roi([[0, 0], [width, 0],
                                [width, height], [0, height]])

    # 4. Queue Analyzer
    q_cfg = config["queue"]
    wt_cfg = config["wait_time"]
    queue_analyzer = QueueAnalyzer(
        roi_manager=roi_manager,
        fps=fps,
        min_dwell_time=q_cfg["min_dwell_time"],
        smoothing_window=q_cfg["smoothing_window"],
        ma_window=wt_cfg["moving_average_window"]
    )

    # 5. Visualizer
    visualizer = Visualizer(output_dir=output_dir, fps=fps)

    # Video writer
    video_writer = None
    if config["output"]["save_video"] and not args.no_save_video:
        video_writer = visualizer.create_video_writer(width, height)
        print(f"Output video will be saved to {output_dir}/output.avi")

    show_display = config["output"]["show_display"] and not args.no_display

    # ---- Main processing loop ----
    print("\nProcessing video...")
    frame_stats_list = []
    frame_num = 0
    start_time = time.time()

    pbar = tqdm(total=total_frames, desc="Frames", unit="frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Step 1: Detect people
        detections = detector.detect(frame)

        # Step 2: Track detections
        tracks = tracker.update(detections)

        # Step 3: Queue analysis
        queue_analyzer.update(tracks, frame_num)

        # Step 4: Get people in ROI for visualization
        active_ids = set(int(t[4]) for t in tracks) if len(tracks) > 0 else set()
        people_in_roi = set(queue_analyzer.get_people_in_roi(active_ids))

        # Step 5: Visualize
        annotated = visualizer.draw_frame(
            frame.copy(), tracks, roi_manager, queue_analyzer, people_in_roi
        )

        # Write output video
        if video_writer is not None:
            video_writer.write(annotated)

        # Show live display
        if show_display:
            cv2.imshow("Retail Checkout Analytics", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nUser requested quit.")
                break
            elif key == ord('p'):
                cv2.waitKey(0)  # Pause

        # Collect stats periodically
        if frame_num % max(1, int(fps)) == 0:
            frame_stats_list.append(queue_analyzer.get_statistics())

        frame_num += 1
        pbar.update(1)

    pbar.close()
    elapsed = time.time() - start_time
    processing_fps = frame_num / max(elapsed, 1e-6)

    print(f"\nProcessed {frame_num} frames in {elapsed:.1f}s "
          f"({processing_fps:.1f} FPS)")

    # Cleanup
    cap.release()
    if video_writer is not None:
        video_writer.release()
    if show_display:
        cv2.destroyAllWindows()

    # ---- Generate outputs ----
    print("\nGenerating summary outputs...")

    # Summary plots
    if config["output"]["save_plots"]:
        visualizer.save_summary_plots(queue_analyzer, frame_num)

    # Statistics CSV
    if config["output"]["save_csv"]:
        visualizer.save_statistics_csv(frame_stats_list)

    # Print final summary
    final_stats = queue_analyzer.get_statistics()
    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)
    print(f"Video duration:      {format_time(vid_info['duration'])}")
    print(f"Frames processed:    {frame_num}")
    print(f"Total arrivals:      {final_stats['total_arrivals']}")
    print(f"Total served:        {final_stats['total_served']}")
    print(f"Avg wait time:       {final_stats['avg_wait_time']:.1f}s")
    print(f"Final queue length:  {final_stats['queue_length']}")
    print(f"Service rate:        {final_stats['service_rate']:.3f} people/s")
    print(f"Arrival rate:        {final_stats['arrival_rate']:.3f} people/s")
    print(f"Queue growth rate:   {final_stats['queue_growth_rate']:+.4f} people/s")
    print("=" * 50)

    wait_times = list(queue_analyzer.get_completed_wait_times().values())
    if wait_times:
        print(f"\nWait time statistics ({len(wait_times)} completed):")
        print(f"  Mean:   {np.mean(wait_times):.1f}s")
        print(f"  Median: {np.median(wait_times):.1f}s")
        print(f"  Min:    {np.min(wait_times):.1f}s")
        print(f"  Max:    {np.max(wait_times):.1f}s")
        print(f"  Std:    {np.std(wait_times):.1f}s")

    print(f"\nOutputs saved to: {output_dir}/")


if __name__ == "__main__":
    main()
