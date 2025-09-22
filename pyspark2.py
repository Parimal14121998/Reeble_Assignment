import os
import cv2
import numpy as np
import json
import subprocess
from pyspark.sql import SparkSession
from python_extract_frames import extract_frames

# Initialize Spark
spark = SparkSession.builder.appName("CricketHighlightDetection").master("local[*]").getOrCreate()
sc = spark.sparkContext


# Detect ball in a partition of frames
def detect_ball_partition(frame_tuples):
    import cv2
    import numpy as np

    # Load YOLO inside each worker
    net = cv2.dnn.readNetFromDarknet("yolo/yolov3.cfg", "yolo/yolov3.weights")
    with open("yolo/coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    results = []
    for idx, frame_path in frame_tuples:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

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
                    break
            if ball_detected:
                break
        results.append((idx, ball_detected))
    return results


# Clip video segments using FFmpeg (faster than moviepy)
def clip_video_segments(video_path, detected_shots, output_folder="clips"):
    os.makedirs(output_folder, exist_ok=True)
    clips = []

    cap = cv2.VideoCapture(video_path)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    for i in range(len(detected_shots) - 1):
        start_time = max(0, detected_shots[i] - 2)
        end_time = min(duration, detected_shots[i + 1] + 2)

        if end_time <= start_time:
            continue

        out_path = os.path.join(output_folder, f"clip_{i}.mp4")

        # ✅ use re-encoding instead of -c copy
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-ss", str(start_time), "-to", str(end_time),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", out_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clips.append(out_path)
    return clips



# Concatenate clips using FFmpeg
def stitch_clips(clips, output="highlight_reel.mp4"):
    if len(clips) == 0:
        print("No valid clips to concatenate.")
        return
    with open("clips_list.txt", "w") as f:
        for c in clips:
            f.write(f"file '{c}'\n")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "clips_list.txt", "-c", "copy", output])
    print(f"Final highlight reel saved as {output}")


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

    frame_skip = 5
    frames_to_process = frames[::frame_skip]

    # Spark parallelization
    rdd = sc.parallelize(frames_to_process, numSlices=8)
    results = rdd.mapPartitions(detect_ball_partition).collect()

    detected_shots = []
    balls_bowled = 0
    balls_played = 0

    # Estimate FPS via OpenCV
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()

    for idx, ball_detected in results:
        if ball_detected:
            shot_time = idx * frame_skip / fps
            detected_shots.append(shot_time)
            balls_bowled += 1
            balls_played += 1

    detected_shots = sorted(set([min(t, duration - 0.01) for t in detected_shots]))

    clips = clip_video_segments(video_path, detected_shots)
    print(f"Number of clips created: {len(clips)}")
    stitch_clips(clips)
    #generate_json_output(balls_bowled, balls_played, 0, 0)


# Run
process_video("reeble2.mp4")
