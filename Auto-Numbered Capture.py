import cv2
import os
import time

# --- ตั้งค่าเบื้องต้น ---
output_dir = 'dataset_captures'  # ชื่อโฟลเดอร์เก็บภาพ
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# เริ่มต้นตัวนับลำดับ (จะไปเช็คไฟล์ล่าสุดในโฟลเดอร์ให้เอง)
existing_files = [f for f in os.listdir(output_dir) if f.endswith('.jpg')]
img_counter = len(existing_files)

# เชื่อมต่อกล้อง
cap = cv2.VideoCapture(1)

print(f"ระบบพร้อมทำงาน! (บันทึกภาพไว้ที่: {output_dir})")
print("กด 's' เพื่อ Capture ภาพ")
print("กด 'q' เพื่อปิดโปรแกรม")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # แสดงตัวเลขจำนวนภาพที่บันทึกไปแล้วบนหน้าจอ Preview
    display_frame = frame.copy()
    cv2.putText(display_frame, f"Captured: {img_counter}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Data Collection Tool", display_frame)

    key = cv2.waitKey(1)

    if key % 256 == ord('q'):
        break
    elif key % 256 == ord('s'):
        # สร้างชื่อไฟล์โดยใช้ ตัวเลขรันลำดับ
        img_name = f"img_{img_counter:04d}.jpg"  # จะได้ชื่อแบบ img_0001.jpg, img_0002.jpg
        file_path = os.path.join(output_dir, img_name)

        # บันทึกไฟล์
        cv2.imwrite(file_path, frame)
        print(f"บันทึกสำเร็จ! -> {img_name}")

        img_counter += 1

cap.release()
cv2.destroyAllWindows()