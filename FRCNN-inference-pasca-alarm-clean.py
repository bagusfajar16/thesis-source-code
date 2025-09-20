import cv2
import torch
import numpy as np
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from collections import deque
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from PIL import Image
import time
import pygame
import threading

class_names = {1: "car", 2: "motorcycle", 3: "person"}
class_colors = {
    1: (0, 0, 255),
    2: (255, 0, 0),
    3: (0, 255, 0),
}

pygame.mixer.init()

def play_alarm_sound(audio_file):
    try:
        if os.path.exists(audio_file):
            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()
    except Exception as e:
        print(f"Error playing alarm sound: {e}")

def is_crossing_line(p1, p2, line_a, line_b):
    def ccw(A, B, C):
        return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
    return ccw(p1, line_a, line_b) != ccw(p2, line_a, line_b) and ccw(p1, p2, line_a) != ccw(p1, p2, line_b)

def draw_gradient_background(frame, x1, y1, x2, y2, color_start=(0, 0, 0), color_end=(50, 50, 50)):
    overlay = frame.copy()
    height = y2 - y1

    for i in range(height):
        alpha = i / height
        color = tuple(int(color_start[j] * (1 - alpha) + color_end[j] * alpha) for j in range(3))
        cv2.line(overlay, (x1, y1 + i), (x2, y1 + i), color, 1)

    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

def detect_model_classes(model_path):
    try:
        checkpoint = torch.load(model_path, map_location='cpu')

        state_dict = None
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        if 'roi_heads.box_predictor.cls_score.weight' in state_dict:
            num_classes = state_dict['roi_heads.box_predictor.cls_score.weight'].shape[0]
            print(f"Detected {num_classes} classes in model")
            return num_classes
        else:
            print("Could not detect number of classes, using default 4")
            return 4

    except Exception as e:
        print(f"Error detecting classes: {e}")
        return 4

def load_faster_rcnn_model(model_path, device='cpu', num_classes=None):
    print(f"Loading Faster R-CNN model from {model_path}...")

    if num_classes is None:
        num_classes = detect_model_classes(model_path)

    model = fasterrcnn_resnet50_fpn(pretrained=False, num_classes=num_classes)

    checkpoint = torch.load(model_path, map_location=device)

    try:
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Try checking if the model architecture matches your checkpoint")
        raise e

    model.to(device)
    model.eval()

    print(f"Model loaded successfully on {device} with {num_classes} classes")
    return model, num_classes

def preprocess_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    tensor_image = transform(pil_image)
    return tensor_image

def run_faster_rcnn_inference(model, frame, device, score_threshold=0.5):
    tensor_image = preprocess_frame(frame)
    tensor_image = tensor_image.to(device)

    with torch.no_grad():
        predictions = model([tensor_image])

    pred = predictions[0]
    boxes = pred['boxes'].cpu().numpy()
    scores = pred['scores'].cpu().numpy()
    labels = pred['labels'].cpu().numpy()

    keep = scores >= score_threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    filtered_boxes = []
    filtered_scores = []
    filtered_labels = []

    for i, label in enumerate(labels):
        if label in [1, 2, 3]:
            filtered_boxes.append(boxes[i])
            filtered_scores.append(scores[i])
            filtered_labels.append(label)

    return np.array(filtered_boxes), np.array(filtered_scores), np.array(filtered_labels)

def show_video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    print(f"Video Info:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps:.1f}")
    print(f"   Total Frames: {total_frames}")
    print(f"   Duration: {duration:.1f} seconds")

    cap.release()
    return {'width': width, 'height': height, 'fps': fps, 'total_frames': total_frames}

def diagonal_line_counter_faster_rcnn_live(model_path, video_path, output_path=None, device='auto',
                                          score_threshold=0.5, show_preview=True, alarm_audio_file="alarm.wav"):
    
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            device = 'cpu'
            print("GPU not available, using CPU")
    else:
        if device == 'cuda' and not torch.cuda.is_available():
            print("CUDA requested but not available, switching to CPU")
            device = 'cpu'

    print(f"Using device: {device.upper()}")

    if os.path.exists(alarm_audio_file):
        print(f"Audio alarm file found: {alarm_audio_file}")
    else:
        print(f"Audio alarm file not found: {alarm_audio_file}")
        print("Audio alarm will be disabled")

    model, num_classes = load_faster_rcnn_model(model_path, device)

    if show_preview:
        video_info = show_video_info(video_path)
        if not video_info:
            return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Recording to: {output_path}")

    line_start = (604, 293)
    line_end = (729, 377)

    if width != 1280 or height != 720:
        scale_x = width / 1280
        scale_y = height / 720
        line_start = (int(604 * scale_x), int(293 * scale_y))
        line_end = (int(729 * scale_x), int(377 * scale_y))
        print(f"Line coordinates adjusted to: {line_start} -> {line_end}")

    next_id = 0
    track_history = {}
    last_positions = {}
    object_class = {}

    car_in = 0
    motor_in = 0
    person_in = 0
    person_out = 0
    pelanggaran = 0
    prev_pelanggaran = 0

    frame_count = 0
    start_time = time.time()

    print("Starting object detection and tracking with Faster R-CNN...")
    print(f"Model info: {num_classes} classes")
    print("Live display started - Press 'q' to quit, 's' to save screenshot")

    pbar = tqdm(total=total_frames, desc="Processing frames", unit="frame")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        pbar.update(1)

        boxes, scores, labels = run_faster_rcnn_inference(model, frame, device, score_threshold)

        if len(boxes) > 0:
            current_centers = {}

            for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
                if label not in [1, 2, 3]:
                    continue

                xmin, ymin, xmax, ymax = map(int, box.tolist())
                cx = int((xmin + xmax) / 2)
                cy = int((ymin + ymax) / 2)
                center = (cx, cy)

                assigned_id = None
                min_dist = float('inf')

                for tid, prev_center in last_positions.items():
                    if object_class[tid] != label:
                        continue

                    dist = np.linalg.norm(np.array(center) - np.array(prev_center))

                    threshold = 50
                    if label == 2:
                        threshold = 80
                    elif label == 3:
                        threshold = 40

                    if dist < threshold and dist < min_dist:
                        assigned_id = tid
                        min_dist = dist

                if assigned_id is None:
                    assigned_id = next_id
                    next_id += 1
                    object_class[assigned_id] = label
                    track_history[assigned_id] = deque(maxlen=2)

                current_centers[assigned_id] = center
                track_history[assigned_id].append(center)
                last_positions[assigned_id] = center

                color = class_colors.get(label, (255, 255, 0))
                name = class_names.get(label, f"Class_{label}")
                label_text = f"{name} ID:{assigned_id}"
                conf_text = f"{score:.2f}"

                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 3)

                label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (xmin, ymin - 30), (xmin + label_size[0] + 10, ymin), color, -1)
                cv2.rectangle(frame, (xmin, ymin - 30), (xmin + label_size[0] + 10, ymin), (255, 255, 255), 2)

                cv2.putText(frame, label_text, (xmin + 2, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(frame, label_text, (xmin, ymin - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            for tid, centers in track_history.items():
                if len(centers) < 2:
                    continue

                p1, p2 = centers[0], centers[1]
                if is_crossing_line(p1, p2, line_start, line_end):
                    obj_class = object_class[tid]

                    if p2[1] > p1[1]:
                        if obj_class == 1:
                            car_in += 1
                        elif obj_class == 2:
                            motor_in += 1
                        elif obj_class == 3:
                            person_in += 1
                    else:
                        if obj_class == 3:
                            person_out += 1

                    track_history[tid].clear()

        if motor_in > 0 and person_out > 0:
            pelanggaran = min(motor_in, person_out)
        else:
            pelanggaran = 0

        if pelanggaran > prev_pelanggaran and os.path.exists(alarm_audio_file):
            alarm_thread = threading.Thread(target=play_alarm_sound, args=(alarm_audio_file,))
            alarm_thread.daemon = True
            alarm_thread.start()
            print(f"VIOLATION DETECTED! Playing alarm sound...")

        prev_pelanggaran = pelanggaran

        cv2.line(frame, line_start, line_end, (255, 255, 255), 8)
        cv2.line(frame, line_start, line_end, (0, 255, 255), 4)
        cv2.line(frame, line_start, line_end, (255, 255, 0), 2)

        panel_width = 400
        panel_height = 160
        panel_x = 20
        panel_y = 20

        draw_gradient_background(frame, panel_x, panel_y, panel_x + panel_width, panel_y + panel_height,
                               (30, 30, 30), (80, 80, 80))

        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 3)
        cv2.rectangle(frame, (panel_x-2, panel_y-2), (panel_x + panel_width+2, panel_y + panel_height+2), (100, 100, 100), 1)

        title_text = f"PARKING MONITORING - Faster R-CNN ({num_classes} classes)"
        cv2.putText(frame, title_text, (panel_x + 10, panel_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.line(frame, (panel_x + 10, panel_y + 30), (panel_x + panel_width - 10, panel_y + 30), (255, 255, 255), 1)

        y_offset = 50
        line_height = 25

        cv2.putText(frame, f"Car In: {car_in}", (panel_x + 15, panel_y + y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.putText(frame, f"Motor In: {motor_in}", (panel_x + 15, panel_y + y_offset + line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Person In: {person_in}", (panel_x + 15, panel_y + y_offset + 2*line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        violation_color = (0, 0, 255) if pelanggaran > 0 else (100, 100, 100)
        if pelanggaran > 0:
            if (frame_count // 10) % 2 == 0:
                violation_color = (0, 0, 255)
            else:
                violation_color = (0, 100, 255)

        cv2.putText(frame, f"Violations: {pelanggaran}", (panel_x + 15, panel_y + y_offset + 3*line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, violation_color, 2)

        cv2.imshow('Parking Monitoring - Faster R-CNN', frame)

        if out:
            out.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nStopped by user")
            break
        elif key == ord('s'):
            screenshot_name = f"screenshot_{frame_count:06d}.jpg"
            cv2.imwrite(screenshot_name, frame)
            print(f"Screenshot saved: {screenshot_name}")

    pbar.close()
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    total_time = time.time() - start_time
    processing_fps = frame_count / total_time

    print(f"\nProcessing completed!")
    print(f"Total time: {total_time:.1f} seconds")
    print(f"Processing speed: {processing_fps:.1f} FPS")
    print(f"\nFinal Results:")
    print(f"   Car In: {car_in}")
    print(f"   Motor In: {motor_in}")
    print(f"   Person In: {person_in}")
    print(f"   Violations: {pelanggaran}")

    if output_path:
        print(f"Video saved: {output_path}")

    return {
        'car_in': car_in,
        'motor_in': motor_in,
        'person_in': person_in,
        'pelanggaran': pelanggaran,
        'processing_time': total_time,
        'processing_fps': processing_fps,
        'total_frames': frame_count,
        'num_classes': num_classes
    }

def setup_anaconda_environment():
    print("Setting up Anaconda environment for Faster R-CNN...")

    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name()}")
        device = 'cuda'
    else:
        print("Using CPU")
        device = 'cpu'

    return device

def main_anaconda_faster_rcnn():
    print("Faster R-CNN Enhanced Object Tracking & Counting - Anaconda Live Display Version with Audio Alarm")
    print("=" * 80)

    device = setup_anaconda_environment()

    MODEL_PATH = "fasterrcnn_resnet50_finetuned.pth"
    VIDEO_PATH = "video_pasca.mp4"
    OUTPUT_PATH = "output_result_fasterrcnn.mp4"
    ALARM_AUDIO_FILE = "Perekaman baru 12.mp3"

    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        print("Please ensure your Faster R-CNN model file (.pth) is in the current directory")
        return None

    if not os.path.exists(VIDEO_PATH):
        print(f"Video file not found: {VIDEO_PATH}")
        print("Please ensure your video file is in the current directory")
        return None

    print(f"Files found:")
    print(f"   Model: {MODEL_PATH}")
    print(f"   Video: {VIDEO_PATH}")
    if os.path.exists(ALARM_AUDIO_FILE):
        print(f"   Audio: {ALARM_AUDIO_FILE}")
    else:
        print(f"   Audio: {ALARM_AUDIO_FILE} (NOT FOUND - alarm disabled)")

    try:
        results = diagonal_line_counter_faster_rcnn_live(
            model_path=MODEL_PATH,
            video_path=VIDEO_PATH,
            output_path=OUTPUT_PATH,
            device=device,
            score_threshold=0.5,
            show_preview=True,
            alarm_audio_file=ALARM_AUDIO_FILE
        )

        if results:
            print(f"\nSuccess! Results summary:")
            for key, value in results.items():
                print(f"   {key}: {value}")

        return results

    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure Faster R-CNN model file (.pth) and video are in the current directory")
        print("2. Check video format (mp4, avi)")
        print("3. Ensure model was trained with correct number of classes")
        print("4. Check if model state dict format is compatible")
        print("5. Make sure OpenCV is installed with GUI support")
        print("6. Install pygame for audio support: pip install pygame")
        print("7. Check audio file format (wav, mp3, ogg)")
        return None

if __name__ == "__main__":
    results = main_anaconda_faster_rcnn()