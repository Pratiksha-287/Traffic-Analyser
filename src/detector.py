# detector.py
# Uses ultralytics YOLO if available. If ultralytics is not installed, it will raise an informative error.
# The detector returns a list of detections: [{'bbox': (x1,y1,x2,y2), 'score':float, 'class_id':int, 'class_name':str, 'centroid':(cx,cy)}]

from typing import List, Dict, Tuple
import numpy as np

class VehicleDetector:
    def __init__(self, model_name='yolov8n.pt', device='cpu', conf_threshold=0.35):
        self.model_name = model_name
        self.device = device
        self.conf_threshold = conf_threshold
        self.model = self._load_model()

        # COCO classes considered as vehicles
        self.vehicle_classes = {'car','motorbike','bus','truck'}

    def _load_model(self):
        try:
            from ultralytics import YOLO
        except Exception as e:
            raise ImportError(
                "ultralytics YOLO not available. Install with: pip install ultralytics\n"
            ) from e
        model = YOLO(self.model_name)
        model.to(self.device)
        return model

    def detect_vehicles(self, frame) -> List[Dict]:
        
        results = self.model(frame, imgsz=640, device=self.device, conf=self.conf_threshold, verbose=False)
        detections = []
        # ultralytics returns iterable results; we take the first (batched) result
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls = int(box.cls.cpu().numpy()[0]) if hasattr(box.cls, 'cpu') else int(box.cls.numpy()[0])
                name = self.model.names.get(cls, str(cls))
                if name not in self.vehicle_classes:
                    continue
                conf = float(box.conf.cpu().numpy()[0]) if hasattr(box.conf, 'cpu') else float(box.conf.numpy()[0])
                xyxy = box.xyxy.cpu().numpy()[0] if hasattr(box.xyxy, 'cpu') else box.xyxy.numpy()[0]
                x1, y1, x2, y2 = map(int, xyxy.tolist())
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'score': conf,
                    'class_id': cls,
                    'class_name': name,
                    'centroid': (cx, cy)
                })
        return detections
