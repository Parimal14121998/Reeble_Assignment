import cv2
import os


def extract_frames(video_path, output_folder="frames"):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Open video file
    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # Save each frame as a separate image
        cv2.imwrite(f"{output_folder}/frame_{frame_count}.jpg", frame)
        frame_count += 1

    cap.release()
    print(f"Extracted {frame_count} frames.")
