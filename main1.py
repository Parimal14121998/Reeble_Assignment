import json
from moviepy.editor import VideoFileClip , concatenate_videoclips
import cv2
import numpy as np
from python_extract_frames import extract_frames
import os

#Ball Detection Using YOLO
def load_yolo_model(config_path, weights_path, names_path):
    net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
    layer_names = net.getLayerNames()

    # Handle both OpenCV 3.x/4.0 (2D array) and newer OpenCV 4.x (1D array)
    try:
        output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    except IndexError:
        output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    with open(names_path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return net, output_layers, classes

def detect_ball(frame, net, output_layers, classes):
    height, width, channels = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids = []
    confidences = []
    boxes = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # Threshold to detect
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


#Detect Shots Using Motion Detection
def detect_shot(frame, prev_frame):
    # Convert frames to grayscale
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    prev_frame_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    # Compute the absolute difference between frames
    frame_diff = cv2.absdiff(prev_frame_gray, frame_gray)
    thresh = cv2.threshold(frame_diff, 50, 255, cv2.THRESH_BINARY)[1]

    # Find contours of the motion area
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Threshold for significant motion
            return True
    return False


#Clip Video Segments Around Detected Shots
def clip_video_segments(video_path, detected_shots, clip_duration=3):
    video = VideoFileClip(video_path)
    clips = []
    video_duration = video.duration
    for i in range(len(detected_shots) - 1):
        start_time = detected_shots[i]  # e.g., start time for this shot
        end_time = detected_shots[i + 1]  # e.g., end time for this shot

        # Ensure the start time and end time are valid
        if start_time >= video_duration:
            print(f"Warning: start_time {start_time} exceeds video duration {video_duration}. Skipping this shot.")
            continue

        if end_time > video_duration:
            print(f"Warning: end_time {end_time} exceeds video duration {video_duration}. Clipping to video duration.")
            end_time = video_duration  # Clip it to the end of the video

        # Now create the subclip safely
        clip = video.subclip(start_time, end_time)
        clips.append(clip)

    return clips


# #Stitch Final Video
# def stitch_clips(clips, output_video_path="highlight_reel.mp4"):
#     final_video = clips[0]
#     for clip in clips[1:]:
#         final_video = final_video.append(clip)
#     final_video.write_videofile(output_video_path, codec="libx264")


def stitch_clips(clips):
    # Concatenate the clips into one video
    final_video = concatenate_videoclips(clips)

    # Write the final video to a file
    final_video.write_videofile("highlight_reel.mp4", codec="libx264")


#Create JSON Output with Metrics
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

    # Load YOLO model
    net, output_layers, classes = load_yolo_model("yolo/yolov3.cfg", "yolo/yolov3.weights", "yolo/coco.names")

    detected_shots = []
    prev_frame = None
    balls_bowled = 0
    balls_played = 0
    offside_shots = 0
    leg_side_shots = 0
    frame_skip = 5  # Skip 4 frames, process every 5th frame
    for i in range(len(os.listdir("frames1"))):
        if i % frame_skip != 0:  # Skip frames that are not part of the frame skip pattern
            continue

        frame = cv2.imread(f"frames1/frame_{i}.jpg")
        boxes, confidences, class_ids = detect_ball(frame, net, output_layers, classes)

        if prev_frame is not None and detect_shot(frame, prev_frame):
            shot_time = i / 12  # Adjusted for 12 FPS, since we're processing every 5th frame
            detected_shots.append(shot_time)

        balls_bowled += 1
        if len(boxes) > 0:
            balls_played += 1

        prev_frame = frame

    video = VideoFileClip(video_path)
    video_duration = video.duration
    detected_shots = [min(shot_time, video_duration - 0.01) for shot_time in detected_shots]

    clips = clip_video_segments(video_path, detected_shots)
    stitch_clips(clips)
    generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots)

# Example usage
process_video("Reeble_input_video.mp4")
