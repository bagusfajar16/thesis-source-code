import cv2
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import numpy as np
from collections import deque
import time
import os
import matplotlib.pyplot as plt
from PIL import Image
import pygame
import threading

class_names = {
    1: "car",
    2: "motorcycle",
    3: "person"
}

target_classes = {
    1: "car",
    2: "motorcycle",
    3: "person"
}

class_colors = {
    1: (0, 100, 255),
    2: (255, 100, 100),
    3: (100, 255, 100)
}

ALARM_AUDIO_PATH = "Perekaman baru 12.mp3"
alarm_playing = False
pygame_initialized = False

def init_audio():
    global pygame_initialized
    try:
        pygame.mixer.init()
        pygame_initialized = True
        print("✅ Audio system initialized")
        return True
    except Exception as e:
        print(f"⚠️ Warning: Audio initialization failed: {e}")
        return False

def play_alarm_audio():
    global alarm_playing
    
    if not pygame_initialized or alarm_playing:
        return
    
    if not os.path.exists(ALARM_AUDIO_PATH):
        print(f"⚠️ Warning: Audio file '{ALARM_AUDIO_PATH}' not found!")
        return
    
    def play_sound():
        global alarm_playing
        try:
            alarm_playing = True
            pygame.mixer.music.load(ALARM_AUDIO_PATH)
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            
            alarm_playing = False
        except Exception as e:
            print(f"⚠️ Warning: Error playing alarm: {e}")
            alarm_playing = False
    
    sound_thread = threading.Thread(target=play_sound)
    sound_thread.daemon = True
    sound_thread.start()

def side(point, A, B):
    return (B[0]-A[0])*(point[1]-A[1]) - (B[1]-A[1])*(point[0]-A[0])

def show_sample_frames(video_path, num_frames=3):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fig, axes = plt.subplots(1, num_frames, figsize=(15, 5))
    if num_frames == 1:
        axes = [axes]

    for i in range(num_frames):
        frame_idx = (i + 1) * total_frames // (num_frames + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            axes[i].imshow(frame_rgb)
            axes[i].set_title(f'Frame {frame_idx}')
            axes[i].axis('off')

    cap.release()
    plt.tight_layout()
    plt.show()

def create_progress_bar(current, total, bar_length=50):
    percent = current / total
    filled_length = int(bar_length * percent)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    return f'|{bar}| {percent:.1%} ({current}/{total})'

def load_faster_rcnn_model(model_path, device='cpu', num_classes=4):
    print(f"📄 Loading Faster R-CNN model from: {model_path}")

    model = fasterrcnn_resnet50_fpn(pretrained=False, num_classes=num_classes)
    checkpoint = torch.load(model_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    print(f"✅ Model loaded successfully on {device}")
    return model

def preprocess_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    tensor = F.to_tensor(pil_image)
    return tensor

def draw_counter_panel(frame, motor_in, person_in, car_in, pelanggaran):
    panel_x, panel_y = 20, 20
    panel_width, panel_height = 320, 200

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 2)

    title_text = "PARKING MONITORING"
    cv2.putText(frame, title_text, (panel_x + 15, panel_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
    cv2.line(frame, (panel_x + 15, panel_y + 40), (panel_x + panel_width - 15, panel_y + 40), (255, 255, 255), 1)

    y_offset = 65
    spacing = 30

    # Motor In
    cv2.circle(frame, (panel_x + 25, panel_y + y_offset), 8, (255, 100, 100), -1)
    cv2.putText(frame, f"Motor In:", (panel_x + 45, panel_y + y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{motor_in}", (panel_x + 250, panel_y + y_offset + 5), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)

    # Person In
    y_offset += spacing
    cv2.circle(frame, (panel_x + 25, panel_y + y_offset), 8, (100, 255, 100), -1)
    cv2.putText(frame, f"Person In:", (panel_x + 45, panel_y + y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{person_in}", (panel_x + 250, panel_y + y_offset + 5), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)

    # Car In
    y_offset += spacing
    cv2.circle(frame, (panel_x + 25, panel_y + y_offset), 8, (0, 100, 255), -1)
    cv2.putText(frame, f"Car In:", (panel_x + 45, panel_y + y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{car_in}", (panel_x + 250, panel_y + y_offset + 5), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)

    # Violations
    y_offset += spacing + 10
    cv2.line(frame, (panel_x + 15, panel_y + y_offset - 5), (panel_x + panel_width - 15, panel_y + y_offset - 5), (255, 255, 255), 1)

    if pelanggaran > 0:
        cv2.circle(frame, (panel_x + 25, panel_y + y_offset + 10), 8, (0, 0, 255), -1)
        cv2.putText(frame, "!", (panel_x + 22, panel_y + y_offset + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    else:
        cv2.circle(frame, (panel_x + 25, panel_y + y_offset + 10), 8, (0, 255, 0), -1)
        cv2.putText(frame, "✓", (panel_x + 20, panel_y + y_offset + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)

    pelanggaran_color = (0, 0, 255) if pelanggaran > 0 else (0, 255, 0)
    cv2.putText(frame, f"Violations:", (panel_x + 45, panel_y + y_offset + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{pelanggaran}", (panel_x + 250, panel_y + y_offset + 15), cv2.FONT_HERSHEY_DUPLEX, 0.8, pelanggaran_color, 2)

def diagonal_line_counter_faster_rcnn_live(model, video_path, device='cpu',
                                          score_threshold=0.5, num_classes=4):
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file '{video_path}' not found!")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"📊 Video Info:")
    print(f"   File: {video_path}")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Total Frames: {total_frames}")
    print(f"   Device: {device.upper()}")
    print(f"   Estimated Duration: {total_frames/fps:.1f} seconds")

    line_start = (103, 350)
    line_end = (1280, 631)

    if width != 1280 or height != 720:
        scale_x = width / 1280
        scale_y = height / 720
        line_start = (int(103 * scale_x), int(350 * scale_y))
        line_end = (int(1280 * scale_x), int(631 * scale_y))
        print(f"🔄 Line coordinates adjusted to: {line_start} -> {line_end}")

    next_id = 0
    track_history = {}
    last_positions = {}
    object_class = {}

    motor_in = 0
    person_in = 0
    person_out = 0
    car_in = 0

    already_counted_motor_in = set()
    already_counted_person_in = set()
    already_counted_person_out = set()
    already_counted_car_in = set()

    previous_pelanggaran = 0
    frame_count = 0
    start_time = time.time()

    print("\n🚀 Starting object tracking and counting...")
    print("📺 Live display started - Press 'q' to quit")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        input_tensor = preprocess_frame(frame).unsqueeze(0).to(device)

        with torch.no_grad():
            predictions = model(input_tensor)

        boxes = predictions[0]['boxes'].cpu().numpy()
        scores = predictions[0]['scores'].cpu().numpy()
        labels = predictions[0]['labels'].cpu().numpy()

        keep = scores >= score_threshold
        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]

        current_centers = {}

        for box, label, score in zip(boxes, labels, scores):
            if label not in target_classes:
                continue

            xmin, ymin, xmax, ymax = map(int, box)
            cx = int((xmin + xmax) / 2)
            cy = int((ymin + ymax) / 2)
            center = (cx, cy)

            assigned_id = None
            min_dist = float('inf')

            for tid, prev_center in last_positions.items():
                if object_class[tid] != label:
                    continue

                dist = np.linalg.norm(np.array(center) - np.array(prev_center))

                if label == 2:  # motorcycle
                    threshold = 100
                elif label == 3:  # person
                    threshold = 60
                else:  # car
                    threshold = 80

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
            name = target_classes.get(label, str(label))
            label_text = f"{name} #{assigned_id}"
            confidence_text = f"{score:.2f}"

            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 3)

            label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (xmin, ymin - 30), (xmin + label_size[0] + 10, ymin), color, -1)
            cv2.putText(frame, label_text, (xmin + 5, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, confidence_text, (xmin + 5, ymax + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        for tid, centers in track_history.items():
            if len(centers) < 2:
                continue

            p1, p2 = centers[0], centers[1]
            obj_cls = object_class[tid]

            side1 = side(p1, line_start, line_end)
            side2 = side(p2, line_start, line_end)

            if side1 * side2 < 0:
                if obj_cls == 2:  # motorcycle
                    if side1 > 0 and side2 < 0:
                        if tid not in already_counted_motor_in:
                            motor_in += 1
                            already_counted_motor_in.add(tid)

                elif obj_cls == 3:  # person
                    if side1 > 0 and side2 < 0:
                        if tid not in already_counted_person_in:
                            person_in += 1
                            already_counted_person_in.add(tid)
                    elif side1 < 0 and side2 > 0:
                        if tid not in already_counted_person_out:
                            person_out += 1
                            already_counted_person_out.add(tid)

                elif obj_cls == 1:  # car
                    if side1 > 0 and side2 < 0:
                        if tid not in already_counted_car_in:
                            car_in += 1
                            already_counted_car_in.add(tid)

                track_history[tid].clear()

        if motor_in > 0:
            pelanggaran = min(motor_in, person_out)
        else:
            pelanggaran = 0

        if pelanggaran > previous_pelanggaran:
            print(f"🚨 VIOLATION DETECTED! Playing alarm...")
            play_alarm_audio()
        
        previous_pelanggaran = pelanggaran

        cv2.line(frame, line_start, line_end, (255, 255, 255), 4)
        cv2.line(frame, (line_start[0]+2, line_start[1]+2), (line_end[0]+2, line_end[1]+2), (100, 100, 100), 2)

        mid_point = ((line_start[0] + line_end[0]) // 2, (line_start[1] + line_end[1]) // 2)
        cv2.arrowedLine(frame, (mid_point[0] - 30, mid_point[1] - 30), (mid_point[0] - 10, mid_point[1] - 10), (0, 255, 0), 2)
        cv2.putText(frame, "IN", (mid_point[0] - 50, mid_point[1] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.arrowedLine(frame, (mid_point[0] + 10, mid_point[1] + 10), (mid_point[0] + 30, mid_point[1] + 30), (0, 0, 255), 2)
        cv2.putText(frame, "OUT", (mid_point[0] + 35, mid_point[1] + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        draw_counter_panel(frame, motor_in, person_in, car_in, pelanggaran)

        status_text = "MONITORING ACTIVE"
        status_color = (0, 255, 0) if pelanggaran == 0 else (0, 165, 255)
        cv2.putText(frame, status_text, (width - 200, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)

        cv2.imshow('Object Tracking - Faster R-CNN', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        frame_count += 1

        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            progress_bar = create_progress_bar(frame_count, total_frames)
            eta = (elapsed / frame_count) * (total_frames - frame_count)
            print(f"\r📈 {progress_bar} - ETA: {eta:.1f}s", end='', flush=True)

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.time() - start_time
    print(f"\n\n✅ Processing complete!")
    print(f"⏱️ Total processing time: {total_time:.1f} seconds")
    print(f"🎯 Processing speed: {frame_count/total_time:.1f} FPS")

    final_pelanggaran = person_out if motor_in > 0 else 0

    print(f"\n📊 Final Statistics:")
    print(f"   🏍️ Motor In: {motor_in}")
    print(f"   👤 Person In: {person_in}")
    print(f"   🚗 Car In: {car_in}")
    print(f"   🚨 Violations: {final_pelanggaran}")

    return {
        'motor_in': motor_in,
        'person_in': person_in,
        'car_in': car_in,
        'person_out': person_out,
        'pelanggaran': final_pelanggaran,
        'processing_time': total_time,
        'fps': frame_count/total_time
    }

def setup_anaconda_environment():
    print("🔧 Setting up environment...")

    if torch.cuda.is_available():
        print(f"🚀 GPU detected: {torch.cuda.get_device_name()}")
        device = 'cuda'
    else:
        print("💻 Using CPU")
        device = 'cpu'

    print(f"✅ PyTorch version: {torch.__version__}")
    print(f"✅ Torchvision version: {torchvision.__version__}")

    init_audio()
    return device

def main_anaconda():
    print("🎯 Faster R-CNN Object Tracking & Counting")
    print("=" * 50)

    device = setup_anaconda_environment()

    MODEL_PATH = 'fasterrcnn_resnet50_finetuned.pth'
    VIDEO_INPUT = '0522 (1) 11 fps.mp4'
    NUM_CLASSES = 4

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found!")
        return None

    if not os.path.exists(VIDEO_INPUT):
        print(f"❌ Video file '{VIDEO_INPUT}' not found!")
        return None

    if not os.path.exists(ALARM_AUDIO_PATH):
        print(f"⚠️ Audio file '{ALARM_AUDIO_PATH}' not found - alarm disabled")
    else:
        print(f"🔊 Audio alarm loaded: {ALARM_AUDIO_PATH}")

    if os.path.exists(VIDEO_INPUT):
        print(f"\n🎬 Video preview: {VIDEO_INPUT}")
        show_sample_frames(VIDEO_INPUT, num_frames=3)

    try:
        model = load_faster_rcnn_model(MODEL_PATH, device, NUM_CLASSES)

        results = diagonal_line_counter_faster_rcnn_live(
            model=model,
            video_path=VIDEO_INPUT,
            device=device,
            score_threshold=0.5,
            num_classes=NUM_CLASSES
        )

        return results

    except Exception as e:
        print(f"❌ Error: {e}")
        return None

if __name__ == "__main__":
    results = main_anaconda()