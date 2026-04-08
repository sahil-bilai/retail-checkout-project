"""
SORT (Simple Online and Realtime Tracking) implementation.

Based on the original SORT algorithm by Alex Bewley:
    Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016).
    Simple online and realtime tracking. ICIP 2016.

Uses Kalman filtering for state estimation and the Hungarian algorithm
for data association via IoU matching.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test, bb_gt):
    """
    Compute IoU between two sets of bounding boxes.

    Args:
        bb_test: (N, 4) array of [x1, y1, x2, y2].
        bb_gt: (M, 4) array of [x1, y1, x2, y2].

    Returns:
        iou_matrix: (N, M) IoU matrix.
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = ((bb_test[..., 2] - bb_test[..., 0]) *
                 (bb_test[..., 3] - bb_test[..., 1]))
    area_gt = ((bb_gt[..., 2] - bb_gt[..., 0]) *
               (bb_gt[..., 3] - bb_gt[..., 1]))

    union = area_test + area_gt - intersection
    iou = np.where(union > 0, intersection / union, 0.0)
    return iou


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Assign detections to tracked objects using the Hungarian algorithm.

    Args:
        detections: (N, 5) array of [x1, y1, x2, y2, conf].
        trackers: (M, 4) array of predicted tracker bounding boxes.
        iou_threshold: Minimum IoU to accept a match.

    Returns:
        matches: (K, 2) array of matched (detection_idx, tracker_idx).
        unmatched_detections: list of unmatched detection indices.
        unmatched_trackers: list of unmatched tracker indices.
    """
    if len(trackers) == 0:
        return (np.empty((0, 2), dtype=int),
                list(range(len(detections))),
                [])

    if len(detections) == 0:
        return (np.empty((0, 2), dtype=int),
                [],
                list(range(len(trackers))))

    iou_matrix = iou_batch(detections[:, :4], trackers)

    # Hungarian algorithm (minimize cost = maximize IoU)
    if min(iou_matrix.shape) > 0:
        row_indices, col_indices = linear_sum_assignment(-iou_matrix)
        matched_indices = np.stack([row_indices, col_indices], axis=1)
    else:
        matched_indices = np.empty((0, 2), dtype=int)

    unmatched_detections = [d for d in range(len(detections))
                           if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(len(trackers))
                         if t not in matched_indices[:, 1]]

    # Filter out low-IoU matches
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, unmatched_detections, unmatched_trackers


class KalmanBoxTracker:
    """
    Single-object tracker using a Kalman filter on bounding box coordinates.

    State vector: [x_center, y_center, area, aspect_ratio,
                   dx, dy, d_area]
    """

    _count = 0

    def __init__(self, bbox):
        """
        Initialize tracker with a bounding box [x1, y1, x2, y2].
        """
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])

        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = self._bbox_to_z(bbox)

        self.time_since_update = 0
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

        KalmanBoxTracker._count += 1
        self.id = KalmanBoxTracker._count

    @staticmethod
    def _bbox_to_z(bbox):
        """Convert [x1, y1, x2, y2] to [cx, cy, area, aspect_ratio]."""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2.0
        cy = bbox[1] + h / 2.0
        area = w * h
        aspect = w / max(h, 1e-6)
        return np.array([cx, cy, area, aspect]).reshape((4, 1))

    @staticmethod
    def _z_to_bbox(z):
        """Convert [cx, cy, area, aspect_ratio] to [x1, y1, x2, y2]."""
        cx, cy, area, aspect = z.flatten()
        area = max(area, 1e-6)
        aspect = max(aspect, 1e-6)
        w = np.sqrt(area * aspect)
        h = area / max(w, 1e-6)
        return np.array([
            cx - w / 2.0,
            cy - h / 2.0,
            cx + w / 2.0,
            cy + h / 2.0
        ])

    def update(self, bbox):
        """Update state with observed bounding box."""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))

    def predict(self):
        """Advance state and return predicted bounding box."""
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self._z_to_bbox(self.kf.x[:4])

    def get_state(self):
        """Return current bounding box estimate."""
        return self._z_to_bbox(self.kf.x[:4])


class SORTTracker:
    """
    SORT multi-object tracker.

    Manages multiple KalmanBoxTracker instances, performing prediction,
    association, and track lifecycle management each frame.
    """

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        """
        Args:
            max_age: Max frames a track survives without detection.
            min_hits: Min consecutive hits to confirm a track.
            iou_threshold: IoU threshold for Hungarian matching.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, detections):
        """
        Update tracker with new detections.

        Args:
            detections: (N, 5) array of [x1, y1, x2, y2, confidence].

        Returns:
            tracks: (M, 5) array of [x1, y1, x2, y2, track_id]
                    for active, confirmed tracks.
        """
        self.frame_count += 1

        # Predict new locations of existing trackers
        predicted_boxes = []
        to_remove = []
        for i, trk in enumerate(self.trackers):
            pos = trk.predict()
            if np.any(np.isnan(pos)):
                to_remove.append(i)
            else:
                predicted_boxes.append(pos)

        for i in reversed(to_remove):
            self.trackers.pop(i)

        predicted_boxes = np.array(predicted_boxes) if predicted_boxes else np.empty((0, 4))

        # Associate detections with trackers
        matched, unmatched_dets, unmatched_trks = \
            associate_detections_to_trackers(
                detections, predicted_boxes, self.iou_threshold
            )

        # Update matched trackers with detection
        for m in matched:
            self.trackers[m[1]].update(detections[m[0], :4])

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(detections[i, :4])
            self.trackers.append(trk)

        # Build output: confirmed tracks only
        output = []
        for trk in reversed(self.trackers):
            state = trk.get_state()
            if (trk.time_since_update < 1 and
                    (trk.hit_streak >= self.min_hits or
                     self.frame_count <= self.min_hits)):
                output.append(np.concatenate([state, [trk.id]]))

        # Remove dead tracks
        self.trackers = [t for t in self.trackers
                        if t.time_since_update <= self.max_age]

        if len(output) > 0:
            return np.stack(output)
        return np.empty((0, 5))

    def reset(self):
        """Reset all tracker state."""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0
