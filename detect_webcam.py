import cv2
from ultralytics import YOLO

# 1. โหลด Model ที่เรา Train มา (ใส่ Path ของไฟล์ best.pt)
model = YOLO('best.pt')

# 2. เปิดการเชื่อมต่อ Webcam (0 คือกล้องตัวหลัก)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ไม่สามารถเปิดกล้องได้")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. ส่งภาพให้ AI ทำนาย (Inference)
    # stream=True ช่วยให้ประมวลผลวิดีโอได้ลื่นไหลขึ้น
    results = model.predict(source=frame, conf=0.5, show=False)

    # 4. วาดผลลัพธ์ลงบนภาพ
    annotated_frame = results[0].plot()

    # 5. แสดงผลหน้าจอ
    cv2.imshow('YOLO11 Object Detection - Webcam', annotated_frame)

    # กด 'q' เพื่อออกจากโปรแกรม
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()