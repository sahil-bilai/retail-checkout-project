"""
Visualization Module.

Draws bounding boxes, track IDs, ROI overlays, and a real-time
statistics panel on video frames. Also generates summary plots.
"""

import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Color palette for tracked individuals
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128),
]


def get_color(track_id):
    """Get a consistent color for a track ID."""
    return COLORS[int(track_id) % len(COLORS)]


class Visualizer:
    """Draw annotations and generate output visualizations."""

    def __init__(self, output_dir="output", fps=30.0):
        self.output_dir = output_dir
        self.fps = fps
        os.makedirs(output_dir, exist_ok=True)

    def draw_frame(self, frame, tracks, roi_manager, queue_analyzer,
                   people_in_roi=None):
        """
        Annotate a single frame with all overlays.

        Args:
            frame: BGR image (modified in place).
            tracks: (N, 5) array of [x1, y1, x2, y2, track_id].
            roi_manager: ROIManager instance.
            queue_analyzer: QueueAnalyzer instance.
            people_in_roi: Set of track IDs inside the ROI.

        Returns:
            Annotated frame.
        """
        # Draw ROI
        roi_manager.draw_roi(frame, color=(0, 255, 0), thickness=2, alpha=0.15)

        # Draw bounding boxes and track IDs
        for trk in tracks:
            x1, y1, x2, y2, tid = trk
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            tid = int(tid)
            color = get_color(tid)
            in_roi = people_in_roi is not None and tid in people_in_roi

            # Thicker box if in ROI
            thickness = 3 if in_roi else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Label
            label = f"ID:{tid}"
            if in_roi:
                label += " [Q]"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                            0.5, 1)
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 6),
                         (x1 + label_size[0] + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Bottom-center dot (reference point)
            bc = (int((x1 + x2) / 2), y2)
            cv2.circle(frame, bc, 4, color, -1)

        # Draw statistics panel
        stats = queue_analyzer.get_statistics()
        self._draw_stats_panel(frame, stats)

        return frame

    def _draw_stats_panel(self, frame, stats):
        """Draw a semi-transparent statistics overlay."""
        h, w = frame.shape[:2]
        panel_w, panel_h = 320, 200
        x_start = w - panel_w - 10
        y_start = 10

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_start, y_start),
                     (x_start + panel_w, y_start + panel_h),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Text
        lines = [
            f"Queue Length: {stats['queue_length']}",
            f"Raw Count: {stats['raw_count']}",
            f"Avg Wait: {stats['avg_wait_time']:.1f}s",
            f"Est. Wait: {stats['estimated_wait']:.1f}s",
            f"Service Rate: {stats['service_rate']:.2f}/s",
            f"Arrival Rate: {stats['arrival_rate']:.2f}/s",
            f"Growth Rate: {stats['queue_growth_rate']:+.3f}/s",
            f"Total Served: {stats['total_served']}",
        ]

        for i, line in enumerate(lines):
            y = y_start + 22 + i * 22
            cv2.putText(frame, line, (x_start + 10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       (255, 255, 255), 1, cv2.LINE_AA)

    def save_summary_plots(self, queue_analyzer, total_frames):
        """
        Generate and save all summary plots.

        Args:
            queue_analyzer: QueueAnalyzer with accumulated data.
            total_frames: Total number of processed frames.
        """
        queue_counts = queue_analyzer.get_all_queue_counts()
        raw_counts = queue_analyzer.get_all_raw_counts()
        fps = self.fps

        if len(queue_counts) == 0:
            return

        time_axis = np.arange(len(queue_counts)) / fps

        # 1. Queue length over time
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Retail Checkout Analytics — Summary", fontsize=14,
                     fontweight='bold')

        ax = axes[0, 0]
        ax.plot(time_axis, raw_counts, alpha=0.3, color='gray',
                label='Raw count')
        ax.plot(time_axis, queue_counts, color='blue',
                label='Filtered count')
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("People in queue")
        ax.set_title("Queue Length Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Wait time distribution
        ax = axes[0, 1]
        wait_times = list(queue_analyzer.get_completed_wait_times().values())
        if wait_times:
            ax.hist(wait_times, bins=max(5, len(wait_times) // 3),
                    color='coral', edgecolor='black', alpha=0.7)
            ax.axvline(np.mean(wait_times), color='red', linestyle='--',
                      label=f'Mean: {np.mean(wait_times):.1f}s')
            ax.axvline(np.median(wait_times), color='blue', linestyle='--',
                      label=f'Median: {np.median(wait_times):.1f}s')
            ax.legend()
        ax.set_xlabel("Wait Time (seconds)")
        ax.set_ylabel("Frequency")
        ax.set_title("Wait Time Distribution")
        ax.grid(True, alpha=0.3)

        # 3. Arrival and departure cumulative plot
        ax = axes[1, 0]
        if queue_analyzer.arrivals:
            arr_times = np.array(queue_analyzer.arrivals) / fps
            ax.step(arr_times, np.arange(1, len(arr_times) + 1),
                    color='green', label='Cumulative arrivals', where='post')
        if queue_analyzer.departures:
            dep_times = np.array(queue_analyzer.departures) / fps
            ax.step(dep_times, np.arange(1, len(dep_times) + 1),
                    color='red', label='Cumulative departures', where='post')
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Cumulative count")
        ax.set_title("Arrivals vs. Departures")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. Queue growth trend (rolling)
        ax = axes[1, 1]
        if len(queue_counts) > 30:
            window = int(min(fps * 10, len(queue_counts) / 3))
            if window >= 2:
                rolling = pd.Series(queue_counts).rolling(
                    window=window, center=True).mean()
                ax.plot(time_axis, rolling, color='purple',
                        label=f'Trend ({window}-frame MA)')
                ax.fill_between(time_axis, 0, rolling.values,
                               alpha=0.2, color='purple')
        ax.plot(time_axis, queue_counts, alpha=0.2, color='gray')
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Queue length (smoothed)")
        ax.set_title("Queue Growth Trend")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, "summary_plots.png")
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Summary plots saved to {plot_path}")

    def save_statistics_csv(self, frame_stats_list):
        """
        Save per-frame statistics to CSV.

        Args:
            frame_stats_list: List of dicts from queue_analyzer.get_statistics().
        """
        if not frame_stats_list:
            return
        df = pd.DataFrame(frame_stats_list)
        csv_path = os.path.join(self.output_dir, "queue_statistics.csv")
        df.to_csv(csv_path, index=False)
        print(f"Statistics CSV saved to {csv_path}")

    def create_video_writer(self, frame_width, frame_height, filename="output.avi"):
        """Create an OpenCV VideoWriter."""
        path = os.path.join(self.output_dir, filename)
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        return cv2.VideoWriter(path, fourcc, self.fps,
                              (frame_width, frame_height))
