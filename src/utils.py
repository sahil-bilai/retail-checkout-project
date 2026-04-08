"""
Utility functions for the Retail Checkout Analytics project.
"""

import os
import yaml
import cv2
import numpy as np


def load_config(config_path="config.yaml"):
    """
    Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_video_info(video_path):
    """
    Get basic video metadata.

    Args:
        video_path: Path to the video file.

    Returns:
        Dictionary with fps, width, height, total_frames, duration.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    info["duration"] = info["total_frames"] / max(info["fps"], 1)
    cap.release()
    return info


def resize_frame(frame, max_width=1280):
    """
    Resize frame to fit within max_width while preserving aspect ratio.
    """
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h))


def format_time(seconds):
    """Format seconds into MM:SS string."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"
