# tracker.py
# Lightweight SORT implementation adapted for clarity and integration
# simplified SORT that uses IOU 

import numpy as np
from collections import OrderedDict

def iou(bb_test, bb_gt):
    # bb = (x1,y1,x2,y2)
    xx1 = max(bb_test[0], bb_gt[0])
    yy1 = max(bb_test[1], bb_gt[1])
    xx2 = min(bb_test[2], bb_gt[2])
    yy2 = min(bb_test[3], bb_gt[3])
    w = max(0., xx2 - xx1)
    h = max(0., yy2 - yy1)
    inter = w * h
    area1 = max(0.0, (bb_test[2]-bb_test[0]) * (bb_test[3]-bb_test[1]))
    area2 = max(0.0, (bb_gt[2]-bb_gt[0]) * (bb_gt[3]-bb_gt[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

class Track:
    def __init__(self, bbox, track_id, max_age=30):
        self.bbox = bbox  # last bbox
        self.id = track_id
        self.age = 0
        self.time_since_update = 0
        self.hits = 1
        self.max_age = max_age
        self.centroids = [self._centroid(bbox)]

    def _centroid(self, bbox):
        x1,y1,x2,y2 = bbox
        return (int((x1+x2)/2), int((y1+y2)/2))

    def update(self, bbox):
        self.bbox = bbox
        self.centroids.append(self._centroid(bbox))
        self.time_since_update = 0
        self.hits += 1

    def predict(self):
        # Very simple: no motion model, just age increment
        self.time_since_update += 1
        self.age += 1

class VehicleTracker:
    def __init__(self, iou_threshold=0.3, max_age=30, min_hits=1):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks = OrderedDict()
        self._next_id = 1

    def update(self, detections):
        
        # Predict (age) all tracks
        for t in self.tracks.values():
            t.predict()

        det_bboxes = [d['bbox'] for d in detections]
        matches, unmatched_dets, unmatched_trks = self._associate_detections_to_tracks(det_bboxes)

        # Update matched tracks
        for trk_idx, det_idx in matches:
            trk_id = list(self.tracks.keys())[trk_idx]
            self.tracks[trk_id].update(det_bboxes[det_idx])

        # Create new tracks for unmatched detections
        for idx in unmatched_dets:
            bbox = det_bboxes[idx]
            trk = Track(bbox, self._next_id, max_age=self.max_age)
            self.tracks[self._next_id] = trk
            self._next_id += 1

        # Remove dead tracks
        to_delete = []
        for trk_id, trk in list(self.tracks.items()):
            if trk.time_since_update > self.max_age:
                to_delete.append(trk_id)
        for td in to_delete:
            del self.tracks[td]

        # Prepare result list
        results = []
        for trk in self.tracks.values():
            if trk.hits >= self.min_hits or trk.time_since_update == 0:
                results.append({'id': trk.id, 'bbox': trk.bbox, 'centroid': trk.centroids[-1], 'hits': trk.hits})

        return results

    def _associate_detections_to_tracks(self, det_bboxes):
        if len(self.tracks) == 0:
            return [], list(range(len(det_bboxes))), []

        iou_matrix = np.zeros((len(self.tracks), len(det_bboxes)), dtype=np.float32)
        track_ids = list(self.tracks.keys())
        for t_idx, trk_id in enumerate(track_ids):
            trk = self.tracks[trk_id]
            for d_idx, db in enumerate(det_bboxes):
                iou_matrix[t_idx, d_idx] = iou(trk.bbox, db)

        matched_indices = []
        # Greedy matching
        for _ in range(min(iou_matrix.shape[0], iou_matrix.shape[1])):
            t, d = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            if iou_matrix[t, d] < self.iou_threshold:
                break
            matched_indices.append((t, d))
            iou_matrix[t, :] = -1
            iou_matrix[:, d] = -1

        matched_tracks = [m[0] for m in matched_indices]
        matched_dets = [m[1] for m in matched_indices]
        unmatched_trks = [i for i in range(len(self.tracks)) if i not in matched_tracks]
        unmatched_dets = [i for i in range(len(det_bboxes)) if i not in matched_dets]

        return matched_indices, unmatched_dets, unmatched_trks

    def reset(self):
        self.tracks = OrderedDict()
        self._next_id = 1
