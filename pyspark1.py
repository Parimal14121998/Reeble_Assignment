import os
import cv2
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips
import json
from pyspark.sql import SparkSession
from python_extract_frames import extract_frames

# Initialize Spark
spark = SparkSession.builder.appName("CricketHighlightDetection").master("local[*]").getOrCreate()
sc = spark.sparkContext


# Detect ball in a partition of frames
def detect_ball_partition(frame_tuples):
    import cv2
    import numpy as np
    results = []

    # Load YOLO model inside each worker
    net = cv2.dnn.readNetFromDarknet("yolo/yolov3.cfg", "yolo/yolov3.weights")
    with open("yolo/coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    for idx, frame_path in frame_tuples:
        frame = cv2.imread(frame_path)
        height, width, _ = frame.shape

        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        ball_detected = 0
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.5 and classes[class_id] == "sports ball":
                    ball_detected = 1
                    break  # Stop at first ball detection
            if ball_detected:
                break
        results.append((idx, ball_detected))
    return results


# Clip video segments around detected shots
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
        clips.append(video.subclip(start_time, end_time))
    return clips


# Stitch clips
def stitch_clips(clips):
    if len(clips) == 0:
        print("No valid clips to concatenate.")
        return
    final_video = concatenate_videoclips(clips)
    final_video.write_videofile("highlight_reel.mp4", codec="libx264")


# Generate JSON output
def generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots):
    data = {
        "balls_bowled": balls_bowled,
        "balls_played": balls_played,
        "offside_shots": offside_shots,
        "leg_side_shots": leg_side_shots
    }
    with open("output_data.json", "w") as f:
        json.dump(data, f)


# Main processing function
def process_video(video_path):
    if not os.path.exists("frames1") or len(os.listdir("frames1")) == 0:
        print("Extracting frames...")
        extract_frames(video_path)
    else:
        print("Frames already exist, skipping extraction.")

    frames = sorted([(idx, os.path.join("frames1", f))
                     for idx, f in enumerate(os.listdir("frames1")) if f.endswith(".jpg")])

    # Skip frames to speed up processing (optional)
    frame_skip = 5
    frames_to_process = frames[::frame_skip]

    # Parallelize frame processing using mapPartitions
    rdd = sc.parallelize(frames_to_process, numSlices=8)  # numSlices = number of partitions/workers
    results = rdd.mapPartitions(detect_ball_partition).collect()

    detected_shots = []
    balls_bowled = 0
    balls_played = 0
    fps = VideoFileClip(video_path).fps

    # Convert frame indices to time
    for idx, ball_detected in results:
        if ball_detected:
            shot_time = idx * frame_skip / fps
            detected_shots.append(shot_time)
            balls_bowled += 1
            balls_played += 1

    # Ensure shot times are within video duration
    video_duration = VideoFileClip(video_path).duration
    detected_shots = [min(t, video_duration - 0.01) for t in detected_shots]

    clips = clip_video_segments(video_path, detected_shots)
    print(f"Number of clips created: {len(clips)}")
    stitch_clips(clips)
    #generate_json_output(balls_bowled, balls_played, 0, 0)


# Run
process_video("reeble2.mp4")
