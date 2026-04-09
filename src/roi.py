import cv2
import numpy as np


class ROIManager:
    def __init__(self, vertices=None):
        self.vertices = None
        self.polygon = None
        if vertices is not None:
            self.set_roi(vertices)

        self._points = []

    def set_roi(self, vertices):
        self.vertices = np.array(vertices, dtype=np.int32)
        self.polygon = self.vertices.reshape((-1, 1, 2))

    def is_inside(self, point):
        if self.polygon is None:
            return False
        result = cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), False)
        return result >= 0

    def is_bbox_inside(self, bbox, method="center"):
        x1, y1, x2, y2 = bbox[:4]
        if method == "bottom_center":
            point = ((x1 + x2) / 2.0, y2)
        else:
            point = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return self.is_inside(point)

    def draw_roi(self, frame, color=(0, 255, 0), thickness=2, alpha=0.2):
        if self.polygon is None:
            return frame

        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.vertices], color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.polylines(frame, [self.vertices], True, color, thickness)

        return frame

    def select_roi_interactive(self, frame):
        self._points = []
        clone = frame.copy()
        window_name = "Define ROI - Click points, 'q' to finish, 'r' to reset, 'c' to cancel"

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self._points.append([x, y])

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, mouse_callback)

        while True:
            display = clone.copy()

            cv2.putText(display, "Click to add ROI vertices",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                       (255, 255, 255), 2)
            cv2.putText(display, "q=finish  r=reset  c=cancel",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       (200, 200, 200), 1)

            for i, pt in enumerate(self._points):
                cv2.circle(display, tuple(pt), 5, (0, 0, 255), -1)
                if i > 0:
                    cv2.line(display, tuple(self._points[i - 1]),
                            tuple(pt), (0, 255, 0), 2)

            if len(self._points) > 2:
                cv2.line(display, tuple(self._points[-1]),
                        tuple(self._points[0]), (0, 255, 0), 1)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('q') and len(self._points) >= 3:
                self.set_roi(self._points)
                cv2.destroyWindow(window_name)
                return True
            elif key == ord('r'):
                self._points = []
            elif key == ord('c'):
                cv2.destroyWindow(window_name)
                return False

    def get_roi_mask(self, frame_shape):
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if self.polygon is not None:
            cv2.fillPoly(mask, [self.vertices], 255)
        return mask
