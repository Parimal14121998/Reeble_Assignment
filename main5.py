import multiprocessing
import json
import cv2
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips
import os
from python_extract_frames import extract_frames

# Ball Detection Using YOLO (same as before)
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
            if confidence > 0.5 and classes[class_id] == "sports ball":  # Only consider sports ball
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    return boxes, confidences, class_ids

# Worker Function to process frames
def process_frame(frame_index, frame, net, output_layers, classes, fps, queue):
    boxes, confidences, class_ids = detect_ball(frame, net, output_layers, classes)
    shot_time = None
    if len(boxes) > 0:
        shot_time = frame_index / fps  # Calculate shot time
    queue.put((frame_index, shot_time, boxes))  # Send result back to the main process

def detect_shot(frame, prev_frame):
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    prev_frame_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    frame_diff = cv2.absdiff(prev_frame_gray, frame_gray)
    thresh = cv2.threshold(frame_diff, 50, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) > 500:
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
        if start_time >= video_duration:
            continue
        if end_time > video_duration:
            end_time = video_duration
        clip = video.subclip(start_time, end_time)
        clips.append(clip)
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

def process_video(video_path):
    if not os.path.exists("frames1") or len(os.listdir("frames1")) == 0:
        print("Extracting frames...")
        extract_frames(video_path)
    else:
        print("Frames already exist, skipping extraction.")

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

    queue = multiprocessing.Queue()  # Queue to receive results from worker processes
    processes = []

    # Start multiprocessing workers
    for i in range(len(frames)):
        if i % frame_skip != 0:
            continue

        frame = cv2.imread(f"frames1/frame_{i}.jpg")

        # Start a worker process for each frame
        p = multiprocessing.Process(target=process_frame, args=(i, frame, net, output_layers, classes, fps, queue))
        processes.append(p)
        p.start()

    # Wait for all processes to finish
    for p in processes:
        p.join()

    # Collect results from the queue
    while not queue.empty():
        frame_index, shot_time, boxes = queue.get()
        if shot_time:
            detected_shots.append(shot_time)
        if len(boxes) > 0:
            balls_bowled += 1
            balls_played += 1

    # Validate shot times
    video_duration = video.duration
    detected_shots = [min(shot_time, video_duration - 0.01) for shot_time in detected_shots]

    clips = clip_video_segments(video_path, detected_shots)
    print(f"Number of clips created: {len(clips)}")
    stitch_clips(clips)
    generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots)

# Example usage
process_video("Reeble_input_video.mp4")
