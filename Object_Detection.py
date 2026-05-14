import cv2
import os
import serial
import time
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# --- 1. ตั้งค่า Serial Port ---
SERIAL_PORT = 'COM3'  # เปลี่ยนเป็นพอร์ตของคุณ เช่น 'COM3' หรือ '/dev/ttyACM0'
BAUD_RATE = 9600

try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)  # รออุปกรณ์เชื่อมต่อ
    print(f"เชื่อมต่อ Serial Port {SERIAL_PORT} สำเร็จ")
except Exception as e:
    print(f"ไม่สามารถเชื่อมต่อ Serial Port ได้: {e}")
    ser = None

# --- 2. ตั้งค่า YOLO และคลาสภาษาไทย ---
model = YOLO('yolo11n.pt')
TARGET_CLASSES = {
    39: "ขวดน้ำ",
    56: "เก้าอี้",
    60: "โต๊ะ"
}

# --- 3. ตั้งค่า Font และ Folder ---
FONT_PATH = 'C:/Windows/Fonts/tahoma.ttf'  # Windows Standard Font
FONT_SIZE = 25
output_dir = 'captured_images'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

try:
    thai_font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
except:
    print("Warning: ไม่พบไฟล์ Font ภาษาไทย โปรแกรมจะรันต่อโดยไม่แสดงข้อความไทย")
    thai_font = None

# --- 4. เริ่มใช้งานกล้อง ---
cap = cv2.VideoCapture(0)

print("--- วิธีใช้งานโปรแกรม ---")
print("กด 's' เพื่อบันทึกภาพ (Save)")
print("กด 'q' เพื่อออกจากโปรแกรม (Quit)")

img_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ประมวลผล AI
    results = model.predict(source=frame, conf=0.5, verbose=False)

    detected_names = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            if class_id in TARGET_CLASSES:
                obj_name = TARGET_CLASSES[class_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detected_names.append(obj_name)

                # วาดกรอบสี่เหลี่ยม
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # วาดภาษาไทย (ถ้าโหลด Font ได้)
                if thai_font:
                    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img_rgb)
                    draw = ImageDraw.Draw(pil_img)
                    text = f"{obj_name} ({conf:.2f})"
                    draw.text((x1, y1 - FONT_SIZE - 5), text, font=thai_font, fill=(0, 255, 0))
                    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # --- 5. ส่งข้อมูลผ่าน Serial ---
    if len(detected_names) > 0 and ser:
        # ส่งรายชื่อวัตถุที่เจอคั่นด้วยคอมมา เช่น "เก้าอี้,ขวดน้ำ\n"
        data_string = ",".join(detected_names) + "\n"
        ser.write(data_string.encode('utf-8'))
        print(f"Serial Send: {data_string.strip()}")

    # แสดงผลบนหน้าจอ
    cv2.imshow("YOLO11 + Thai + Serial + Capture", frame)

    # รับค่าจากคีย์บอร์ด
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("ปิดโปรแกรม...")
        break
    elif key == ord('s'):
        img_name = os.path.join(output_dir, f"capture_{img_counter}.png")
        cv2.imwrite(img_name, frame)
        print(f"บันทึกภาพสำเร็จ: {img_name}")
        img_counter += 1

# ปิดทรัพยากร
cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close()