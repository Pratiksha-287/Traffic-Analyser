# lane_counter.py
# Defines lanes as polygons and counts vehicles when their centroid is inside a lane for the first time.
# For robustness we mark vehicle IDs as counted per lane so duplicates are avoided.

import cv2
import numpy as np

class LaneCounter:
    def __init__(self, lane_polygons: dict):
        """
        lane_polygons: dict mapping lane_id -> polygon points list (Nx2)
        Example:
            {1: [(x1,y1),(x2,y2)...], 2: [...], 3: [...]}
        """
        self.lanes = {lid: np.array(poly, dtype=np.int32) for lid, poly in lane_polygons.items()}
        self.vehicle_counts = {lid: 0 for lid in self.lanes.keys()}
        self.counted_vehicles = {lid: set() for lid in self.lanes.keys()}

    def update(self, tracked_objects):
        """
        tracked_objects: list of dicts {'id':int, 'centroid':(cx,cy), 'bbox':(...)}
        a vehicle counted consider for a lane the first time its centroid is inside that lane polygon.
        """
        for obj in tracked_objects:
            vid = obj['id']
            cx, cy = obj['centroid']
            for lid, poly in self.lanes.items():
                inside = cv2.pointPolygonTest(poly, (int(cx), int(cy)), False) >= 0
                if inside and (vid not in self.counted_vehicles[lid]):
                    self.counted_vehicles[lid].add(vid)
                    self.vehicle_counts[lid] += 1

    def get_counts(self):
        return dict(self.vehicle_counts)

    def get_lane_polygons(self):
        return self.lanes

    def reset(self):
        self.vehicle_counts = {lid: 0 for lid in self.lanes.keys()}
        self.counted_vehicles = {lid: set() for lid in self.lanes.keys()}
