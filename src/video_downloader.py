# Video download present locally.this script is a simple video player that opens a video file and displays it frame by frame.
# It uses OpenCV to handle video reading and display.

import cv2

def main():
    video_path = "traffic.mp4"  # Ensure this file is in the same directory as this script
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Traffic Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()