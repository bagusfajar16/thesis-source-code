import cv2
import torch
import numpy as np
from ultralytics import YOLO
from collections import deque
import time
import os
import pygame

class_names = {1: "car", 2: "motorcycle", 3: "person"}
class_colors = {
    1: (0, 100, 255),
    2: (255, 100, 100),
    3: (100, 255, 100),
}

def side(point, A, B):
    return (B[0]-A[0])*(point[1]-A[1]) - (B[1]-A[1])*(point[0]-A[0])

def create_progress_bar(current, total, bar_length=50):
    percent = current / total
    filled_length = int(bar_length * percent)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    return f'|{bar}| {percent:.1%} ({current}/{total})'

def draw_rounded_rectangle(img, pt1, pt2, color, thickness, radius=10):
    x1, y1 = pt1
    x2, y2 = pt2

    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)

    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)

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

    cv2.circle(frame, (panel_x + 25, panel_y + y_offset), 8, (255, 100, 100), -1)
    cv2.putText(frame, f"Motor In:", (panel_x + 45, panel_y + y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{motor_in}", (panel_x + 250, panel_y + y_offset + 5), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)

    y_offset += spacing
    cv2.circle(frame, (panel_x + 25, panel_y + y_offset), 8, (100, 255, 100), -1)
    cv2.putText(frame, f"Person In:", (panel_x + 45, panel_y + y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{person_in}", (panel_x + 250, panel_y + y_offset + 5), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)

    y_offset += spacing
    cv2.circle(frame, (panel_x + 25, panel_y + y_offset), 8, (0, 100, 255), -1)
    cv2.putText(frame, f"Car In:", (panel_x + 45, panel_y + y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"{car_in}", (panel_x + 250, panel_y + y_offset + 5), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 2)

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

def initialize_alarm_system(alarm_path):
    try:
        pygame.mixer.init()
        
        if alarm_path and os.path.exists(alarm_path):
            print(f"🔊 Alarm system initialized with: {alarm_path}")
            return alarm_path
        else:
            print(f"⚠️ Alarm file '{alarm_path}' not found!")
            print("💡 Please make sure the alarm file exists or update ALARM_PATH")
            return None
    except Exception as e:
        print(f"⚠️ Failed to initialize alarm system: {e}")
        return None

def play_alarm(alarm_path):
    try:
        if alarm_path and os.path.exists(alarm_path):
            pygame.mixer.music.load(alarm_path)
            pygame.mixer.music.play()
    except Exception as e:
        print(f"⚠️ Failed to play alarm: {e}")

def diagonal_line_counter_live(model, video_path, alarm_path=None, device='cpu', score_threshold=0.5):
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file '{video_path}' tidak ditemukan!")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Tidak bisa membuka video '{video_path}'")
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
    print(f"\n🔴 LIVE DISPLAY MODE - Press 'q' to quit")

    alarm_path = initialize_alarm_system(alarm_path)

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

    last_pelanggaran = 0
    last_alarm_time = 0

    frame_count = 0
    start_time = time.time()

    print("\n🚀 Starting live object tracking and counting...")

    cv2.namedWindow('YOLOv10 Live Tracking', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('YOLOv10 Live Tracking', 1280, 720)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]

        if results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            labels = results.boxes.cls.cpu().numpy().astype(int)

            keep = scores >= score_threshold
            boxes = boxes[keep]
            labels = labels[keep]
            scores = scores[keep]

            current_centers = {}

            for box, label, score in zip(boxes, labels, scores):
                adjusted_label = label + 1
                if adjusted_label not in [1, 2, 3]:
                    continue

                xmin, ymin, xmax, ymax = map(int, box)
                cx = int((xmin + xmax) / 2)
                cy = int((ymin + ymax) / 2)
                center = (cx, cy)

                assigned_id = None
                min_dist = float('inf')

                for tid, prev_center in last_positions.items():
                    if object_class[tid] != adjusted_label:
                        continue

                    dist = np.linalg.norm(np.array(center) - np.array(prev_center))

                    if adjusted_label == 2:
                        threshold = 100
                    elif adjusted_label == 3:
                        threshold = 60
                    else:
                        threshold = 80

                    if dist < threshold and dist < min_dist:
                        assigned_id = tid
                        min_dist = dist

                if assigned_id is None:
                    assigned_id = next_id
                    next_id += 1
                    object_class[assigned_id] = adjusted_label
                    track_history[assigned_id] = deque(maxlen=2)

                current_centers[assigned_id] = center
                track_history[assigned_id].append(center)
                last_positions[assigned_id] = center

                color = class_colors.get(adjusted_label, (255, 255, 0))
                name = class_names.get(adjusted_label, str(adjusted_label))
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
                    if obj_cls == 2:
                        if side1 > 0 and side2 < 0:
                            if tid not in already_counted_motor_in:
                                motor_in += 1
                                already_counted_motor_in.add(tid)

                    elif obj_cls == 3:
                        if side1 > 0 and side2 < 0:
                            if tid not in already_counted_person_in:
                                person_in += 1
                                already_counted_person_in.add(tid)
                        elif side1 < 0 and side2 > 0:
                            if tid not in already_counted_person_out:
                                person_out += 1
                                already_counted_person_out.add(tid)

                    elif obj_cls == 1:
                        if side1 > 0 and side2 < 0:
                            if tid not in already_counted_car_in:
                                car_in += 1
                                already_counted_car_in.add(tid)

                    track_history[tid].clear()

        if motor_in > 0:
            pelanggaran = min(motor_in, person_out)
        else:
            pelanggaran = 0

        current_time = time.time()
        if pelanggaran > last_pelanggaran and alarm_path:
            if current_time - last_alarm_time > 3.0:
                play_alarm(alarm_path)
                last_alarm_time = current_time
                print(f"\n🚨 ALARM! Violation detected: {pelanggaran}")

        last_pelanggaran = pelanggaran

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

        cv2.imshow('YOLOv10 Live Tracking', frame)

        frame_count += 1

        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            progress_bar = create_progress_bar(frame_count, total_frames)
            eta = (elapsed / frame_count) * (total_frames - frame_count) if frame_count > 0 else 0
            print(f"\r📈 {progress_bar} - ETA: {eta:.1f}s - Motor:{motor_in} Person:{person_in} Car:{car_in} Violations:{pelanggaran}", end='', flush=True)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print(f"\n\nℹ️ Stopped by user at frame {frame_count}")
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()

    total_time = time.time() - start_time
    print(f"\n\n✅ Live tracking selesai!")
    print(f"⏱️ Total time: {total_time:.1f} seconds")
    print(f"🎯 Processing speed: {frame_count/total_time:.1f} FPS")

    final_pelanggaran = person_out if motor_in > 0 else 0

    print(f"\n📊 Final Statistics:")
    print(f"   🏍️ Motor In: {motor_in}")
    print(f"   👤 Person In: {person_in}")
    print(f"   🚗 Car In: {car_in}")
    print(f"   🚨 Violations: {final_pelanggaran}")
    print(f"\n💡 Violation Logic:")
    print(f"   - Motors entered: {motor_in}")
    print(f"   - Persons exited: {person_out}")
    print(f"   - Violations calculated: {final_pelanggaran} (only if motors > 0)")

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
    print("🔧 Setting up Anaconda environment...")

    if torch.cuda.is_available():
        print(f"🚀 GPU detected: {torch.cuda.get_device_name()}")
        device = 'cuda'
    else:
        print("💻 Using CPU")
        device = 'cpu'

    return device

def main_anaconda():
    print("🎯 YOLOv10 Object Tracking & Counting - Live Display Version")
    print("=" * 60)

    device = setup_anaconda_environment()

    MODEL_PATH = 'best.pt'
    VIDEO_INPUT = '0522 (1) 11 fps.mp4'
    ALARM_PATH = 'Perekaman baru 12.mp3'

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found!")
        print("💡 Please make sure the model file exists in the current directory")
        print("    or update MODEL_PATH with the correct path")
        return None

    if not os.path.exists(VIDEO_INPUT):
        print(f"❌ Video file '{VIDEO_INPUT}' not found!")
        print("💡 Please make sure the video file exists in the current directory")
        print("    or update VIDEO_INPUT with the correct path")
        return None

    try:
        print(f"\n📦 Loading model: {MODEL_PATH}")
        model = YOLO(MODEL_PATH)
        print("✅ Model loaded successfully!")

        print(f"\n🔴 Starting live display...")
        print("💡 Controls:")
        print("   - Press 'q' to quit")
        print("   - Window will show live tracking results")
        print("   - 🔊 Alarm will sound when violations detected")

        results = diagonal_line_counter_live(
            model=model,
            video_path=VIDEO_INPUT,
            alarm_path=ALARM_PATH,
            device=device,
            score_threshold=0.5
        )

        return results

    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Troubleshooting:")
        print("1. Pastikan file model (.pt) dan video ada di directory yang benar")
        print("2. Periksa format video (mp4, avi)")
        print("3. Pastikan model YOLO kompatibel")
        print("4. Pastikan OpenCV terinstall dengan GUI support")
        print("5. Install pygame untuk audio: pip install pygame")
        return None

if __name__ == "__main__":
    results = main_anaconda()