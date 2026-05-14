#myProgram
from ultralytics import YOLO
import cv2
from datetime import datetime

# โหลด model
model = YOLO("best.pt")

# เปิด Webcam
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ ไม่สามารถเปิด Webcam ได้")
    exit()

# ดึงค่า resolution และ fps จากกล้อง
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30
fps = 30

# ตั้งชื่อไฟล์ตามวันเวลาอัตโนมัติ
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = f"output_{timestamp}.mp4"

# สร้าง VideoWriter
out = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

is_recording = False  # สถานะการบันทึก

print("✅ เปิด Webcam สำเร็จ")
print("📌 กด 'r' เพื่อเริ่ม/หยุดบันทึก")
print("📌 กด 'q' เพื่อออกจากโปรแกรม")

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
        save=False,
        show_labels=True,
        show_conf=True,
        verbose=False,
    )

    # วาด bounding box ลงบน frame
    annotated_frame = results[0].plot()

    # บันทึก frame ถ้ากำลัง record อยู่
    if is_recording:
        out.write(annotated_frame)

    # แสดง indicator มุมบนซ้าย
    if is_recording:
        cv2.circle(annotated_frame, (20, 20), 10, (0, 0, 255), -1)   # วงกลมแดง
        cv2.putText(annotated_frame, "REC", (38, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(annotated_frame, "Press 'R' to Record", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # แสดงชื่อไฟล์ที่บันทึกมุมล่างซ้าย
    cv2.putText(annotated_frame, f"File: {output_path}", (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("YOLO Webcam Detection", annotated_frame)

    key = cv2.waitKey(1) & 0xFF

    # กด 'r' เพื่อ toggle บันทึก
    if key == ord("r"):
        is_recording = not is_recording
        if is_recording:
            print(f"🔴 เริ่มบันทึก → {output_path}")
        else:
            print(f"⏹️  หยุดบันทึก → บันทึกไว้ที่ {output_path}")

    # กด 'q' เพื่อออก
    elif key == ord("q"):
        print("👋 ปิดโปรแกรม")
        break

# คืนทรัพยากร
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ ไฟล์วิดีโอบันทึกที่: {output_path}")