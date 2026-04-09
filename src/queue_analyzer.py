from collections import defaultdict

import numpy as np


class QueueAnalyzer:
    def __init__(self, roi_manager, fps=30.0, min_dwell_time=2.0,
                 smoothing_window=15, ma_window=5):
        self.roi = roi_manager
        self.fps = fps
        self.min_dwell_frames = int(min_dwell_time * fps)
        self.smoothing_window = smoothing_window
        self.ma_window = ma_window

        self.track_state = defaultdict(lambda: {
            "entry_frame": None,
            "exit_frame": None,
            "in_roi": False,
            "frames_in_roi": 0,
            "positions": []
        })

        self.completed_waits = {}
        self.queue_counts = []
        self.raw_queue_counts = []
        self.arrivals = []
        self.departures = []
        self.current_frame = 0

    def update(self, tracks, frame_num):
        self.current_frame = frame_num
        active_ids = set()

        for trk in tracks:
            bbox = trk[:4]
            track_id = int(trk[4])
            active_ids.add(track_id)
            inside = self.roi.is_bbox_inside(bbox, method="bottom_center")
            state = self.track_state[track_id]

            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            state["positions"].append((cx, cy, frame_num))

            if inside:
                if not state["in_roi"]:
                    state["in_roi"] = True
                    state["entry_frame"] = frame_num
                    state["exit_frame"] = None
                    self.arrivals.append(frame_num)
                state["frames_in_roi"] += 1
            else:
                if state["in_roi"]:
                    state["in_roi"] = False
                    state["exit_frame"] = frame_num
                    self.departures.append(frame_num)

                    if (state["entry_frame"] is not None and
                            state["frames_in_roi"] >= self.min_dwell_frames):
                        wait_frames = frame_num - state["entry_frame"]
                        self.completed_waits[track_id] = wait_frames / self.fps

                    state["frames_in_roi"] = 0

        raw_count = 0
        filtered_count = 0
        for tid, state in self.track_state.items():
            if state["in_roi"] and tid in active_ids:
                raw_count += 1
                if state["frames_in_roi"] >= self.min_dwell_frames:
                    filtered_count += 1

        self.raw_queue_counts.append(raw_count)
        self.queue_counts.append(filtered_count)

    def get_current_queue_length(self):
        if not self.queue_counts:
            return 0
        window = self.queue_counts[-self.smoothing_window:]
        return int(round(np.mean(window)))

    def get_current_raw_count(self):
        if not self.raw_queue_counts:
            return 0
        return self.raw_queue_counts[-1]

    def get_average_wait_time(self):
        if not self.completed_waits:
            return 0.0
        recent = list(self.completed_waits.values())[-self.ma_window:]
        return np.mean(recent)

    def get_estimated_wait_time(self):
        service_rate = self.get_service_rate()
        queue_len = self.get_current_queue_length()

        if service_rate > 0 and queue_len > 0:
            return queue_len / service_rate
        elif self.completed_waits:
            return self.get_average_wait_time()
        return 0.0

    def get_service_rate(self):
        if len(self.departures) < 2:
            return 0.0
        window_size = min(10, len(self.departures))
        recent_deps = self.departures[-window_size:]
        time_span = (recent_deps[-1] - recent_deps[0]) / self.fps
        if time_span > 0:
            return (window_size - 1) / time_span
        return 0.0

    def get_arrival_rate(self):
        if len(self.arrivals) < 2:
            return 0.0
        window_size = min(10, len(self.arrivals))
        recent_arrs = self.arrivals[-window_size:]
        time_span = (recent_arrs[-1] - recent_arrs[0]) / self.fps
        if time_span > 0:
            return (window_size - 1) / time_span
        return 0.0

    def get_queue_growth_rate(self, window_seconds=30):
        window_frames = int(window_seconds * self.fps)
        if len(self.queue_counts) < 2:
            return 0.0
        counts = self.queue_counts[-window_frames:]
        if len(counts) < 2:
            return 0.0
        x = np.arange(len(counts))
        coeffs = np.polyfit(x, counts, 1)
        return coeffs[0] * self.fps

    def get_people_in_roi(self, active_track_ids=None):
        result = []
        for tid, state in self.track_state.items():
            if state["in_roi"]:
                if active_track_ids is None or tid in active_track_ids:
                    result.append(tid)
        return result

    def get_statistics(self):
        return {
            "frame": self.current_frame,
            "time_seconds": self.current_frame / self.fps,
            "queue_length": self.get_current_queue_length(),
            "raw_count": self.get_current_raw_count(),
            "avg_wait_time": self.get_average_wait_time(),
            "estimated_wait": self.get_estimated_wait_time(),
            "service_rate": self.get_service_rate(),
            "arrival_rate": self.get_arrival_rate(),
            "queue_growth_rate": self.get_queue_growth_rate(),
            "total_served": len(self.completed_waits),
            "total_arrivals": len(self.arrivals),
            "total_departures": len(self.departures),
        }

    def get_all_queue_counts(self):
        return np.array(self.queue_counts)

    def get_all_raw_counts(self):
        return np.array(self.raw_queue_counts)

    def get_completed_wait_times(self):
        return dict(self.completed_waits)
