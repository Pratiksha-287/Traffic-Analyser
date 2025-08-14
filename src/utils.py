# utils.py
import cv2
import pandas as pd
import numpy as np
from typing import List, Dict

def draw_lanes(frame, lanes: Dict[int, np.ndarray]):
    # lanes: dict lane_id -> np.ndarray Nx2 int32
    for lid, poly in lanes.items():
        pts = poly.reshape((-1,1,2))
        cv2.polylines(frame, [pts], isClosed=True, color=(0,255,0), thickness=2)
        # Put lane id label
        M = cv2.moments(poly)
        if M['m00'] != 0:
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
            cv2.putText(frame, f'Lane {lid}', (cx-30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return frame

def overlay_counts(frame, counts: Dict[int,int]):
    base_y = 30
    for i, (lid, cnt) in enumerate(sorted(counts.items())):
        y = base_y + i*30
        text = f'Lane {lid}: {cnt}'
        (w,h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (10, y-20), (12+w, y+8), (0,0,0), -1)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    return frame

def export_to_csv(data: List[Dict], filename: str):
    # data: list of dicts with keys vehicle_id, lane_number, frame_count, timestamp
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
