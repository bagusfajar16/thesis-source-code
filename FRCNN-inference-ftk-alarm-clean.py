import cv2
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import numpy as np
from collections import deque
from tqdm import tqdm
from PIL import Image
import pygame

pygame.mixer.init()

class_names = {0: "car", 1: "motorcycle", 2: "person"}
class_colors = {
    0: (0, 255, 0),
    1: (0, 165, 255),
    2: (255, 100, 255),
}

def load_faster_rcnn_model(model_path, device):
    model = fasterrcnn_resnet50_fpn(pretrained=False, num_classes=4)

    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model

def detect_objects(model, frame, device, confidence_threshold=0.25):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image)
    image_tensor = F.to_tensor(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(image_tensor)

    boxes = predictions[0]['boxes'].cpu().numpy()
    scores = predictions[0]['scores'].cpu().numpy()
    labels = predictions[0]['labels'].cpu().numpy()

    keep_indices = scores >= confidence_threshold
    boxes = boxes[keep_indices]
    scores = scores[keep_indices]
    labels = labels[keep_indices]

    labels = labels - 1

    return boxes, scores, labels

def is_crossing_line_v2(p1, p2, line_a, line_b):
    def orientation(p, q, r):
        val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
        if val == 0:
            return 0
        return 1 if val > 0 else 2

    def on_segment(p, q, r):
        return (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and
                q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1]))

    o1 = orientation(p1, p2, line_a)
    o2 = orientation(p1, p2, line_b)
    o3 = orientation(line_a, line_b, p1)
    o4 = orientation(line_a, line_b, p2)

    if o1 != o2 and o3 != o4:
        return True

    if (o1 == 0 and on_segment(p1, line_a, p2)) or \
       (o2 == 0 and on_segment(p1, line_b, p2)) or \
       (o3 == 0 and on_segment(line_a, p1, line_b)) or \
       (o4 == 0 and on_segment(line_a, p2, line_b)):
        return True

    return False

def draw_simple_ui(frame, motor_in, person_in, car_in, person_out, pelanggaran):
    cv2.rectangle(frame, (10, 10), (400, 180), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, 10), (400, 180), (255, 255, 255), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2

    cv2.putText(frame, "PARKING MONITORING", (20, 35), font, 0.8, (255, 255, 255), thickness)

    cv2.putText(frame, f"Motor IN: {motor_in}", (20, 65), font, scale, (0, 255, 255), thickness)
    cv2.putText(frame, f"Car IN: {car_in}", (20, 90), font, scale, (0, 255, 0), thickness)
    cv2.putText(frame, f"Person IN: {person_in}", (20, 115), font, scale, (255, 255, 100), thickness)
    cv2.putText(frame, f"Person OUT: {person_out}", (20, 140), font, scale, (255, 150, 150), thickness)

    violation_color = (0, 0, 255) if pelanggaran > 0 else (100, 255, 100)
    cv2.putText(frame, f"PELANGGARAN: {pelanggaran}", (20, 165), font, scale, violation_color, thickness)

    return frame

def play_alarm_sound(audio_file):
    try:
        pygame.mixer.music.load(audio_file)
        pygame.mixer.music.play()
    except pygame.error as e:
        print(f"Error playing audio: {e}")
    except FileNotFoundError:
        print(f"Audio file not found: {audio_file}")

def dual_line_counter_anaconda(model_path, video_path, output_path, audio_file="alarm.wav", score_threshold=0.25, save_video=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading Faster R-CNN model...")
    model = load_faster_rcnn_model(model_path, device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")

    out = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Will save output video to: {output_path}")

    pbar = tqdm(total=total_frames, desc="Processing frames")

    line1_start, line1_end = (1080, 307), (376, 712)
    line2_start, line2_end = (800, 712), (1208, 340)

    next_id = 0
    track_history = {}
    last_positions = {}
    object_class = {}
    counted_line1 = set()
    counted_line2 = set()
    disappeared_objects = {}

    motor_in = 0
    person_in = 0
    car_in = 0
    person_out = 0

    kendaraan_di_parkir = set()

    FLASH_DURATION = 20
    line1_flash_counter = 0
    line2_flash_counter = 0

    frame_count = 0
    
    last_pelanggaran = 0
    alarm_cooldown = 0
    ALARM_COOLDOWN_FRAMES = 30

    print("Starting processing...")
    print("Press 'q' to quit or ESC to exit")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Reached end of video")
                break

            frame_count += 1

            boxes, scores, labels = detect_objects(model, frame, device, score_threshold)
            current_centers = {}

            for i in range(len(boxes)):
                cls_id = int(labels[i])
                conf = scores[i]

                if cls_id not in class_names:
                    continue

                x1, y1, x2, y2 = map(int, boxes[i])
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                center = (cx, cy)

                assigned_id = None
                for tid, prev_center in last_positions.items():
                    if object_class.get(tid) != cls_id:
                        continue
                    if np.linalg.norm(np.array(center) - np.array(prev_center)) < 80:
                        assigned_id = tid
                        break

                if assigned_id is None:
                    assigned_id = next_id
                    next_id += 1
                    object_class[assigned_id] = cls_id
                    track_history[assigned_id] = deque(maxlen=30)

                current_centers[assigned_id] = center
                track_history[assigned_id].append(center)
                last_positions[assigned_id] = center

                if assigned_id in disappeared_objects:
                    del disappeared_objects[assigned_id]

                color = class_colors.get(cls_id, (255, 255, 0))
                name = class_names.get(cls_id, str(cls_id))

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label_text = f"{name} ID:{assigned_id}"
                cv2.putText(frame, label_text, (x1, y1 - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            for tid in list(track_history.keys()):
                if tid not in current_centers:
                    if tid not in disappeared_objects:
                        disappeared_objects[tid] = 0
                    disappeared_objects[tid] += 1

                    if disappeared_objects[tid] > 15:
                        if tid in track_history:
                            del track_history[tid]
                        if tid in last_positions:
                            del last_positions[tid]
                        if tid in object_class:
                            del object_class[tid]
                        del disappeared_objects[tid]

            for tid, centers in track_history.items():
                if len(centers) < 2:
                    continue

                p1, p2 = centers[-2], centers[-1]
                label = object_class[tid]

                if is_crossing_line_v2(p1, p2, line1_start, line1_end) and tid not in counted_line1:
                    counted_line1.add(tid)
                    line1_flash_counter = FLASH_DURATION

                    if label == 1:
                        motor_in += 1
                        kendaraan_di_parkir.add(tid)
                        print(f"[IN] Motor ID {tid} masuk")
                    elif label == 0:
                        car_in += 1
                        kendaraan_di_parkir.add(tid)
                        print(f"[IN] Car ID {tid} masuk")
                    elif label == 2:
                        person_in += 1
                        print(f"[IN] Person ID {tid} masuk")

                if is_crossing_line_v2(p1, p2, line2_start, line2_end) and tid not in counted_line2:
                    counted_line2.add(tid)
                    if label == 2:
                        person_out += 1
                        line2_flash_counter = FLASH_DURATION
                        print(f"[OUT] Person ID {tid} keluar")

            if motor_in > 0 and person_out > 0:
                pelanggaran = min(motor_in, person_out)
            else:
                pelanggaran = 0

            if pelanggaran > last_pelanggaran and alarm_cooldown <= 0:
                print(f"ALARM! Pelanggaran detected: {pelanggaran}")
                play_alarm_sound(audio_file)
                alarm_cooldown = ALARM_COOLDOWN_FRAMES
            
            last_pelanggaran = pelanggaran
            alarm_cooldown = max(0, alarm_cooldown - 1)

            line1_flash_counter = max(0, line1_flash_counter - 1)
            line2_flash_counter = max(0, line2_flash_counter - 1)

            line1_color = (0, 255, 255) if line1_flash_counter > 0 else (0, 255, 0)
            line2_color = (255, 100, 255) if line2_flash_counter > 0 else (255, 255, 0)

            cv2.line(frame, line1_start, line1_end, line1_color, 4)
            cv2.line(frame, line2_start, line2_end, line2_color, 4)

            cv2.circle(frame, line1_start, 8, line1_color, -1)
            cv2.circle(frame, line1_end, 8, line1_color, -1)
            cv2.circle(frame, line2_start, 8, line2_color, -1)
            cv2.circle(frame, line2_end, 8, line2_color, -1)

            frame = draw_simple_ui(frame, motor_in, person_in, car_in, person_out, pelanggaran)

            if out is not None:
                out.write(frame)

            cv2.imshow('Parking Violation Detection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("\nProcessing stopped by user")
                break

            pbar.update(1)

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    except Exception as e:
        print(f"Error during processing: {e}")
    finally:
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        pbar.close()

    print(f"\nProcessing completed!")
    if save_video:
        print(f"Video saved to: {output_path}")
    print(f"\nFINAL STATISTICS:")
    print(f"Motor IN: {motor_in}")
    print(f"Car IN: {car_in}")
    print(f"Person IN: {person_in}")
    print(f"Person OUT: {person_out}")
    print(f"VIOLATIONS: {pelanggaran}")

    return {
        'motor_in': motor_in,
        'car_in': car_in,
        'person_in': person_in,
        'person_out': person_out,
        'pelanggaran': pelanggaran,
        'total_frames_processed': frame_count
    }

if __name__ == "__main__":
    model_path = "fasterrcnn_resnet50_finetuned.pth"
    video_path = "0517 11 fps.mp4"
    output_path = "output_video_faster_rcnn.mp4"
    audio_file = "Perekaman baru 12.mp3"

    print("Simple Parking Violation Detection with Faster R-CNN + Audio Alarm")
    print(f"Model: {model_path}")
    print(f"Video: {video_path}")
    print(f"Output: {output_path}")
    print(f"Audio: {audio_file}")

    try:
        results = dual_line_counter_anaconda(
            model_path=model_path,
            video_path=video_path,
            output_path=output_path,
            audio_file=audio_file,
            score_threshold=0.5,
            save_video=True
        )

        print("\nFinal Results:")
        for key, value in results.items():
            print(f"   {key}: {value}")

    except FileNotFoundError as e:
        print(f"File not found: {e}")
        print("Make sure to upload your model, video, and audio files first!")
    except Exception as e:
        print(f"Error: {e}")