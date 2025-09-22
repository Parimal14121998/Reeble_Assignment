🏏 Cricket Highlight Detection Pipeline
This project processes cricket match videos and automatically generates a highlight reel of batting shots, using YOLO object detection + OpenCV + FFmpeg.

The workflow is structured in functions so it’s easy to understand, extend, and explain to others.
⚡ Functional Flow
1. Frame Extraction
Extract frames from the video (so we can process images instead of decoding the video repeatedly).

Function: extract_frames(video_path)
2. YOLO Model Loading
Load the YOLOv3 object detection model. It detects objects like 'sports ball'.

Function: load_yolo()
3. Ball Detection in Frames
Process a batch of frames, run YOLO, and record timestamps when the ball is detected.

Function: process_frame_batch(args)
4. Parallel Processing
PySpark/Python’s multiprocessing.Pool to run detection in parallel across CPU cores.

5. Clip Extraction
For each detection, cut a video segment (-2s to +2s) around the event using FFmpeg.

Function: clip_video_segments(video_path, detected_shots, output_folder)
6. Concatenate Clips
Join all the clips into one highlight reel.

Function: stitch_clips(clips, output='highlight_reel.mp4')
7. Metadata Output
Save statistics as JSON.

Function: generate_json_output(balls_bowled, balls_played, offside_shots, leg_side_shots)
8. Main Pipeline
Tie everything together.

Function: process_video(video_path)
📂 Pipeline Diagram
Input Video (reeble2.mp4)
        │
        ▼
 [Extract Frames]
        │
        ▼
 [YOLO Ball Detection]  →  [Shot Timestamps]
        │
        ▼
 [Clip Segments]        →  individual clips
        │
        ▼
 [Stitch Clips]         →  highlight_reel.mp4
        │
        ▼
 [Save Stats]           →  output_data.json
