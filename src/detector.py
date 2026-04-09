import numpy as np
import cv2

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
except ImportError:
    _ULTRALYTICS_AVAILABLE = False


class PersonDetector:
    def __init__(self, model_name="yolov8n.pt", confidence=0.35,
                 iou_threshold=0.45, device=""):
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device

        if _ULTRALYTICS_AVAILABLE:
            self.backend = "yolov8"
            self.model = YOLO(model_name)
            print(f"[Detector] Using YOLOv8 ({model_name})")
        else:
            self.backend = "hog"
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            print("[Detector] Using HOG+SVM (install 'ultralytics' for YOLOv8)")

    def detect(self, frame):
        if self.backend == "yolov8":
            return self._detect_yolo(frame)
        return self._detect_hog(frame)

    def _detect_yolo(self, frame):
        results = self.model(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=[0],
            device=self.device,
            verbose=False
        )
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    detections.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf])
        return np.array(detections) if detections else np.empty((0, 5))

    def _detect_hog(self, frame):
        h, w = frame.shape[:2]
        scale = min(1.0, 800.0 / max(h, w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))

        boxes, weights = self.hog.detectMultiScale(
            small,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05,
            hitThreshold=0.0
        )

        if len(boxes) == 0:
            return np.empty((0, 5))

        detections = []
        for (bx, by, bw, bh), w_score in zip(boxes, weights):
            x1 = int(bx / scale)
            y1 = int(by / scale)
            x2 = int((bx + bw) / scale)
            y2 = int((by + bh) / scale)
            conf = float(np.clip(w_score, 0.0, 1.0))
            detections.append([x1, y1, x2, y2, conf])

        detections = np.array(detections)
        return self._nms(detections)

    def _nms(self, detections, iou_thresh=0.45):
        if len(detections) == 0:
            return detections

        x1 = detections[:, 0]
        y1 = detections[:, 1]
        x2 = detections[:, 2]
        y2 = detections[:, 3]
        scores = detections[:, 4]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]

        return detections[keep]
