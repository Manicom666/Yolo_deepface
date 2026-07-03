import os
import cv2
from ultralytics import YOLO
from deepface import DeepFace

# === НАСТРОЙКИ ПУТЕЙ ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "Test_yoloplusdeepface")
MODEL_PATH = os.path.join(SCRIPT_DIR, "yolov8n.pt")

print(f"Папка скрипта: {SCRIPT_DIR}")
print(f"База лиц: {os.path.exists(DB_PATH)}")

# === ЗАГРУЗКА МОДЕЛЕЙ ===
model = YOLO("yolov8n.pt")  # скачается автоматически если нет

# === ОТКРЫТИЕ ВЕБ-КАМЕРЫ ===
# 0 — встроенная камера, 1 — внешняя USB-камера
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ОШИБКА: Не удалось открыть веб-камеру!")
    exit()

# Настройки камеры (опционально)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Параметры видео для сохранения
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Камера: {width}x{height} @ {fps} FPS")
print("Нажми 'q' для выхода или 'r' для переключения распознавания")
print("Обработка началась...")

frame_count = 0
recognition_enabled = True  # переключатель распознавания лиц

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ошибка чтения кадра с камеры!")
        break
    
    frame_count += 1
    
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
            
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            
            face = frame[y1:y2, x1:x2]
            
            # Распознавание лица
            name = "Unknown"
            
            if recognition_enabled:
                try:
                    dfs = DeepFace.find(
                        face, 
                        db_path=DB_PATH, 
                        enforce_detection=False,
                        silent=True
                    )
                    if dfs and len(dfs[0]) > 0:
                        identity_path = dfs[0]["identity"].iloc[0]
                        name = os.path.basename(os.path.dirname(identity_path))
                except Exception as e:
                    pass  # оставляем "Unknown"
            
            # Рисуем рамку и имя
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Показываем статус распознавания
    status_text = f"Recognition: {'ON' if recognition_enabled else 'OFF'}"
    cv2.putText(frame, status_text, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Показываем результат
    cv2.imshow("Webcam - YOLO + DeepFace", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("Прервано пользователем.")
        break
    elif key == ord("r"):
        recognition_enabled = not recognition_enabled
        print(f"Распознавание: {'ВКЛ' if recognition_enabled else 'ВЫКЛ'}")

# === ЗАВЕРШЕНИЕ ===
cap.release()
cv2.destroyAllWindows()

print(f"\nГотово! Обработано кадров: {frame_count}")