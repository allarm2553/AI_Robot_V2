from ultralytics import YOLO
import cv2

# โหลด model
model = YOLO("best.pt")

# เปิด Webcam (0 = กล้องตัวแรก, 1 = กล้องตัวที่สอง)
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ ไม่สามารถเปิด Webcam ได้")
    exit()

print("✅ เปิด Webcam สำเร็จ — กด 'q' เพื่อออก")

while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ ไม่สามารถอ่าน frame ได้")
        break

    # Predict แต่ละ frame
    results = model.predict(
        source=frame,
        conf=0.5,
        iou=0.45,
        save=False,       # ไม่บันทึกไฟล์ (realtime)
        show_labels=True,
        show_conf=True,
        verbose=False,    # ปิด log ใน terminal
    )

    # วาด bounding box ลงบน frame
    annotated_frame = results[0].plot()

    # แสดงผล
    cv2.imshow("YOLO Webcam Detection", annotated_frame)

    # กด 'q' เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("👋 ปิดโปรแกรม")
        break

# คืนทรัพยากร
cap.release()
cv2.destroyAllWindows()