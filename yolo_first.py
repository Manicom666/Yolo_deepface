import os
import cv2
from ultralytics import YOLO
from deepface import DeepFace

# === НАСТРОЙКИ ПУТЕЙ ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_INPUT = os.path.join(SCRIPT_DIR, "video.mp4")
VIDEO_OUTPUT = os.path.join(SCRIPT_DIR, "video_result.mp4")
DB_PATH = os.path.join(SCRIPT_DIR, "Test_yoloplusdeepface")
MODEL_PATH = os.path.join(SCRIPT_DIR, "yolov8n.pt")

print(f"Папка скрипта: {SCRIPT_DIR}")
print(f"Видео вход: {os.path.exists(VIDEO_INPUT)}")
print(f"База лиц: {os.path.exists(DB_PATH)}")

# === ЗАГРУЗКА МОДЕЛЕЙ ===
model = YOLO("yolov8n.pt")  # скачается автоматически если нет

# === ОТКРЫТИЕ ВИДЕО ===
cap = cv2.VideoCapture(VIDEO_INPUT)
if not cap.isOpened():
    print("ОШИБКА: Не удалось открыть видео!")
    exit()

# Параметры видео для сохранения
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # кодек MP4

out = cv2.VideoWriter(VIDEO_OUTPUT, fourcc, fps, (width, height))

print(f"FPS: {fps}, Размер: {width}x{height}")
print("Обработка началась... (нажми 'q' для выхода или подожди окончания)")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Видео закончилось.")
        break
    
    frame_count += 1
    if frame_count % 30 == 0:
        print(f"Обработано кадров: {frame_count}")
    
    # Детекция людей (class 0 = person)
    results = model(frame, classes=[0], verbose=False)
    
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) > 0 else []
        
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            
            # Проверка границ
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 - x1 < 20 or y2 - y1 < 20:  # слишком маленький кроп
                continue
            
            face = frame[y1:y2, x1:x2]
            
            # Распознавание лица
            name = "Unknown"
            try:
                dfs = DeepFace.find(
                    face, 
                    db_path=DB_PATH, 
                    enforce_detection=False,
                    silent=True
                )
                # dfs — список датафреймов, берём первый
                if dfs and len(dfs[0]) > 0:
                    # Путь вида: faces_db/Ivan/photo.jpg → имя = Ivan
                    identity_path = dfs[0]["identity"].iloc[0]
                    name = os.path.basename(os.path.dirname(identity_path))
            except Exception as e:
                pass  # оставляем "Unknown"
            
            # Рисуем рамку и имя
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Показываем и сохраняем
    cv2.imshow("Result", frame)
    out.write(frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Прервано пользователем.")
        break

# === ЗАВЕРШЕНИЕ ===
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\nГотово! Обработано кадров: {frame_count}")
print(f"Сохранено в: {VIDEO_OUTPUT}")
print(f"Размер файла: {os.path.getsize(VIDEO_OUTPUT) / 1024 / 1024:.1f} MB")