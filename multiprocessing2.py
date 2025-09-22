import os
import cv2
import numpy as np
import json
import subprocess
from multiprocessing import Pool, cpu_count
from python_extract_frames import extract_frames


# -----------------------------
# YOLO Loader
# -----------------------------
def load_yolo():
    net = cv2.dnn.readNetFromDarknet("yolo/yolov3.cfg", "yolo/yolov3.weights")
    with open("yolo/coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    return net, classes, output_layers


# -----------------------------
# Worker function (per process)
# -----------------------------
def process_frame_batch(args):
    frame_batch, frame_skip, fps = args
    net, classes, output_layers = load_yolo()
    results = []

    for idx, frame_path in frame_batch:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416),
                                     (0, 0, 0), True, crop=False)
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

        if ball_detected:
            shot_time = idx * frame_skip / fps
            results.append(shot_time)

    return results


# -----------------------------
# Clip video segments using FFmpeg
# -----------------------------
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

        # re-encode for safety
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-ss", str(start_time), "-to", str(end_time),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", out_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clips.append(out_path)
    return clips


# -----------------------------
# Concatenate clips
# -----------------------------
def stitch_clips(clips, output="highlight_reel.mp4"):
    if len(clips) == 0:
        print("⚠️ No valid clips to concatenate.")
        return
    with open("clips_list.txt", "w") as f:
        for c in clips:
            f.write(f"file '{c}'\n")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", "clips_list.txt", "-c", "copy", output
    ])
    print(f"✅ Final highlight reel saved as {output}")


# -----------------------------
# Save JSON metadata
# -----------------------------
def generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots):
    data = {
        "balls_bowled": balls_bowled,
        "balls_played": balls_played,
        "offside_shots": offside_shots,
        "leg_side_shots": leg_side_shots
    }
    with open("output_data.json", "w") as f:
        json.dump(data, f, indent=2)


# -----------------------------
# Main
# -----------------------------
def process_video(video_path):
    if not os.path.exists("frames") or len(os.listdir("frames")) == 0:
        print("Extracting frames...")
        extract_frames(video_path)
    else:
        print("Frames already exist, skipping extraction.")

    frames = sorted([(idx, os.path.join("frames", f))
                     for idx, f in enumerate(os.listdir("frames")) if f.endswith(".jpg")])

    frame_skip = 5
    frames_to_process = frames[::frame_skip]

    # Video FPS + duration
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()

    # Split frames into batches for workers
    num_workers = min(cpu_count(), 4)  # don’t overload system
    batch_size = len(frames_to_process) // num_workers + 1
    frame_batches = [frames_to_process[i:i + batch_size] for i in range(0, len(frames_to_process), batch_size)]

    # Run multiprocessing
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_frame_batch, [(batch, frame_skip, fps) for batch in frame_batches])

    # Flatten results
    detected_shots = sorted(set([min(t, duration - 0.01) for sub in results for t in sub]))

    balls_bowled = len(detected_shots)
    balls_played = len(detected_shots)

    # Clip video
    clips = clip_video_segments(video_path, detected_shots)
    print(f"🎥 Number of clips created: {len(clips)}")

    # Final reel
    stitch_clips(clips)

    # Save metadata
    generate_json_output(balls_bowled, balls_played, 0, 0)


# Run
if __name__ == "__main__":
    process_video("reeble2.mp4")
