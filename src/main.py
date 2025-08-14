# main.py
import os
import cv2
import datetime
from detector import VehicleDetector
from tracker import VehicleTracker
from lane_counter import LaneCounter
from utils import draw_lanes, overlay_counts, export_to_csv

VIDEO_PATH = os.path.join('src', 'traffic.mp4')
OUTPUT_CSV = 'vehicle_counts.csv'
OUTPUT_VIDEO = 'annotated_output.mp4'

def format_timestamp(seconds):
    return str(datetime.timedelta(seconds=round(seconds,3)))

def main():
    # Initialize detector (YOLOv8 small for speed)
    detector = VehicleDetector(model_name='yolov8n.pt', device='cpu', conf_threshold=0.35)
    tracker = VehicleTracker(iou_threshold=0.3, max_age=30, min_hits=1)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video at {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Example baseline polygons defined on a 1280x720 canvas, scale to actual video size
    base_w, base_h = 1280, 720
    scale_x = width / base_w
    scale_y = height / base_h

    lane_polys_base = {
    1: [ (0,450),  (450, 450),(450, 720), (0, 720)],   # Left straight lane
    2: [(500, 500), (730, 500), (730, 720), (500, 720)],   # Middle straight lane
    3: [(750, 720), (900, 500), (1280, 500), (1280, 720)]  # Right turning lane
    
    }
    
    # Scale polygons
    lane_polys = {}
    for lid, pts in lane_polys_base.items():
        scaled = [(int(x*scale_x), int(y*scale_y)) for (x,y) in pts]
        lane_polys[lid] = scaled

    lane_counter = LaneCounter(lane_polys)

    # Video writer for annotated output (same size and FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    frame_idx = 0
    vehicle_records = []  # list of dicts to export to CSV (one row per vehicle per lane)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect_vehicles(frame)  # list of dicts
        tracked = tracker.update(detections)          # list of dicts with id, bbox, centroid

        # Update lane counts (this internally avoids double counting same vehicle in same lane)
        lane_counter.update(tracked)

        # Prepare perframe overlay and collect per vehicle perlane records
        counts = lane_counter.get_counts()
        # annotate bounding boxes and ids
        for t in tracked:
            x1,y1,x2,y2 = t['bbox']
            vid = t['id']
            cx,cy = t['centroid']
            cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
            cv2.putText(frame, str(vid), (cx-10, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
        # draw lanes and counts
        draw_lanes(frame, lane_counter.get_lane_polygons())
        overlay_counts(frame, counts)

        # For CSV: write entries for vehicles that have been counted in a lane (ensure unique entries)
        for lid, vids in lane_counter.counted_vehicles.items():
            for vid in vids:
                already = any((r['vehicle_id']==vid and r['lane_number']==lid) for r in vehicle_records)
                if not already:
                    # We approximate frame_count = number of times the object has been updated (not exact)
                    # Find track in tracker.tracks if available (best effort)
                    frame_count = 0
                    timestamp = format_timestamp(frame_idx / fps)
                    vehicle_records.append({
                        'vehicle_id': vid,
                        'lane_number': lid,
                        'frame_count': frame_count,
                        'timestamp': timestamp
                    })

        out_writer.write(frame)
        cv2.imshow('Traffic Analysis', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        frame_idx += 1

    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()


    export_to_csv(vehicle_records, OUTPUT_CSV)

    # Final summary print
    final_counts = lane_counter.get_counts()
    print("Final vehicle counts per lane:")
    for lid, cnt in final_counts.items():
        print(f"Lane {lid}: {cnt}")

if __name__ == '__main__':
    main()
