import json
import cv2
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips
import os
from python_extract_frames import extract_frames
import multiprocessing


# Ball Detection Using YOLO
def load_yolo_model(config_path, weights_path, names_path):
    net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    with open(names_path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return net, output_layers, classes


def detect_ball(frame, net, output_layers, classes):
    height, width, channels = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids, confidences, boxes = [], [], []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # Only consider high-confidence detections
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Debugging: Print what YOLO detects
    for i, class_id in enumerate(class_ids):
        print(f"Detected: {classes[class_id]} with confidence: {confidences[i]}")

    return boxes, confidences, class_ids



# Detect Shots Using Motion Detection
def detect_shot(frame, prev_frame):
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    prev_frame_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    frame_diff = cv2.absdiff(prev_frame_gray, frame_gray)
    thresh = cv2.threshold(frame_diff, 50, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Adjust this threshold for shot detection
            return True
    return False



# Clip Video Segments Around Detected Shots
def clip_video_segments(video_path, detected_shots):
    video = VideoFileClip(video_path)
    clips = []
    video_duration = video.duration
    for i in range(len(detected_shots) - 1):
        start_time = detected_shots[i]
        end_time = detected_shots[i + 1]
        if start_time >= video_duration or end_time >= video_duration or start_time >= end_time:
            print(f"Skipping invalid segment: start_time={start_time}, end_time={end_time}")
            continue

        clip = video.subclip(start_time, end_time)
        clips.append(clip)

    print(f"Number of clips created: {len(clips)}")  # Debugging line
    return clips


def stitch_clips(clips):
    final_video = concatenate_videoclips(clips)
    final_video.write_videofile("highlight_reel.mp4", codec="libx264")


# Generate JSON Output with Metrics
def generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots):
    data = {
        "balls_bowled": balls_bowled,
        "balls_played": balls_played,
        "offside_shots": offside_shots,
        "leg_side_shots": leg_side_shots
    }
    with open("output_data.json", "w") as json_file:
        json.dump(data, json_file)


# Placeholder for Offside Shot Detection (Needs to be Implemented)
def is_offside_shot(frame):
    # Add your logic here for offside shot detection based on the frame
    return False


# Placeholder for Leg-side Shot Detection (Needs to be Implemented)
def is_leg_side_shot(frame):
    # Add your logic here for leg-side shot detection based on the frame
    return False


# Function to process each frame with YOLO
def process_frame_yolo(frame_index, frame, net, output_layers, classes, prev_frame, fps):
    boxes, confidences, class_ids = detect_ball(frame, net, output_layers, classes)

    detected_shots = []
    if prev_frame is not None and detect_shot(frame, prev_frame, motion_threshold=60, contour_area_threshold=800):
        shot_time = frame_index / fps  # Convert frame index to time in seconds
        detected_shots.append(shot_time)

    return detected_shots, boxes  # Return detected shots and boxes (if needed)


def process_video(video_path):
    if not os.path.exists("frames1") or len(os.listdir("frames1")) == 0:
        print("Extracting frames...")
        extract_frames(video_path)
    else:
        print("Frames already exist, skipping extraction.")

    # Load YOLO model
    net, output_layers, classes = load_yolo_model("yolo/yolov3.cfg", "yolo/yolov3.weights", "yolo/coco.names")

    detected_shots = []
    prev_frame = None
    balls_bowled = 0
    balls_played = 0
    offside_shots = 0
    leg_side_shots = 0
    video = VideoFileClip(video_path)
    fps = video.fps
    frame_skip = 5
    frames = os.listdir("frames1")

    # Create a pool of worker processes
    pool = multiprocessing.Pool(processes=4)  # Use all available CPU cores
    results = []

    # Process frames using multiprocessing
    for i in range(len(frames)):
        if i % frame_skip != 0:
            continue

        frame = cv2.imread(f"frames1/frame_{i}.jpg")
        # Apply multiprocessing to process the frame with YOLO detection
        results.append(pool.apply_async(process_frame_yolo, (i, frame, net, output_layers, classes, prev_frame, fps)))

    pool.close()
    pool.join()

    # Collect results and process detected shots
    for result in results:
        detected_shots_from_result, boxes = result.get()
        # Add the detected shot times to the main list
        detected_shots.extend(detected_shots_from_result)

        # Update ball counts
        balls_bowled += 1
        if len(boxes) > 0:
            balls_played += 1

    # Ensure shot times do not exceed video duration
    video_duration = video.duration
    detected_shots = [min(shot_time, video_duration - 0.01) for shot_time in detected_shots]

    # Clip video segments based on detected shot times
    clips = clip_video_segments(video_path, detected_shots)
    clips = [clip.resize(width=1920).set_fps(fps) for clip in clips]  # Ensure same resolution and fps for clips
    stitch_clips(clips)

    # Generate JSON output with the counts
    generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots)


# Example usage
process_video("Reeble_input_video.mp4")
