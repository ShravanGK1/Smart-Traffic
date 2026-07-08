import cv2
import numpy as np
import multiprocessing
import time
from ultralytics import YOLO
from sklearn.ensemble import RandomForestRegressor

# Load YOLOv8 model
yolo_model = YOLO("yolov8n.pt")  

def train_signal_timing_model():
    X = np.array([
        [10, 15, 8, 12],
        [20, 25, 10, 18],
        [5, 3, 7, 9],
        [30, 35, 20, 25]
    ])
    y = np.array([40, 70, 20, 90])  

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

def detect_vehicles(frame):
    original_height, original_width = frame.shape[:2]
    
    frame_resized = cv2.resize(frame, (640, 480))  # Resize for YOLO processing
    results = yolo_model(frame_resized, conf=0.5, verbose=False)  

    vehicle_count = 0
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls in [2, 3, 5, 7]:  # Vehicles: Car, Motorcycle, Bus, Truck
                vehicle_count += 1
                x1, y1, x2, y2 = box.xyxy[0].tolist()  # Extract float values
                x1, y1, x2, y2 = int(x1 * original_width / 640), int(y1 * original_height / 480), int(x2 * original_width / 640), int(y2 * original_height / 480)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Draw correct bounding box

    return vehicle_count, frame

def process_lane(video_path, result_dict, index):
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        vehicle_count, processed_frame = detect_vehicles(frame)
        result_dict[index] = vehicle_count  # Store vehicle count
        
        # Display vehicle count on video
        cv2.putText(processed_frame, f"Lane {index+1}: {vehicle_count} Vehicles",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow(f"Lane {index+1}", processed_frame)  

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    video_paths = ["traffic.mp4", "traffic.mp4", "redSignal.mp4", "redSignal.mp4"]
    model = train_signal_timing_model()

    manager = multiprocessing.Manager()
    result_dict = manager.dict({i: 0 for i in range(4)})

    processes = []
    for i in range(4):
        p = multiprocessing.Process(target=process_lane, args=(video_paths[i], result_dict, i))
        processes.append(p)
        p.start()

    while True:
        time.sleep(2)  
        
        lane_results = [result_dict[i] for i in range(4)]
        north_south = lane_results[0] + lane_results[1]
        east_west = lane_results[2] + lane_results[3]

        signal_durations = model.predict([lane_results])[0]

        ns_time = max(5, (north_south / max(1, north_south + east_west)) * signal_durations)
        ew_time = max(5, (east_west / max(1, north_south + east_west)) * signal_durations)

        print(f"🚦 North-South Green: {ns_time:.2f} sec | East-West Red")
        time.sleep(ns_time)

        print(f"🚦 East-West Green: {ew_time:.2f} sec | North-South Red")
        time.sleep(ew_time)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for p in processes:
        p.terminate()

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
