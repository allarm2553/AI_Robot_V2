import cv2
import os
import serial
import time
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# --- 1. ตั้งค่า Serial Port ---
SERIAL_PORT = 'COM3'
BAUD_RATE = 9600

try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    print(f"เชื่อมต่อ Serial Port {SERIAL_PORT} สำเร็จ")
except Exception as e:
    print(f"ไม่สามารถเชื่อมต่อ Serial Port ได้: {e}")
    ser = None

# --- 2. ตั้งค่า YOLO ---
model = YOLO('yolo11n.pt')

# Mapping ภาษาไทยสำหรับวัตถุหลัก (วัตถุอื่นที่ไม่มีในนี้จะส่งเป็นภาษาอังกฤษตาม Model)
THAI_NAMES = {
    39: "ขวดน้ำ",
    56: "เก้าอี้",
    60: "โต๊ะ",
    0: "คน",
    63: "โน้ตบุ๊ก",
    67: "โทรศัพท์มือถือ"
}

# --- 3. ตั้งค่า Font และ Folder ---
FONT_PATH = 'C:/Windows/Fonts/tahoma.ttf'
FONT_SIZE = 25
output_dir = 'captured_images'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

try:
    thai_font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
except:
    thai_font = None

# --- 4. เริ่มใช้งานกล้อง ---
cap = cv2.VideoCapture(0)
img_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ประมวลผล AI
    results = model.predict(source=frame, conf=0.5, verbose=False)

    detected_this_frame = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ตรวจสอบชื่อวัตถุ: ถ้ามีใน Dictionary ไทยให้ใช้ภาษาไทย ถ้าไม่มีให้ใช้ชื่อ English จาก Model
            obj_name = THAI_NAMES.get(class_id, model.names[class_id])
            detected_this_frame.append(obj_name)

            # วาดกรอบสี่เหลี่ยม
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # วาดชื่อวัตถุบนจอ
            if thai_font:
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
                draw = ImageDraw.Draw(pil_img)
                text = f"{obj_name} ({conf:.2f})"
                draw.text((x1, y1 - FONT_SIZE - 5), text, font=thai_font, fill=(0, 255, 0))
                frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # --- 5. ฟังก์ชัน Serial Write เมื่อเจอ "วัตถุใดๆ" ---
    if len(detected_this_frame) > 0 and ser:
        # รวมชื่อวัตถุทั้งหมดที่เจอในเฟรมนี้ ส่งออกไปครั้งเดียว
        # เช่น "คน,โทรศัพท์มือถือ,แก้วน้ำ\n"
        output_data = ",".join(detected_this_frame) + "\n"

        try:
            ser.write(output_data.encode('utf-8'))
            print(f"ส่งข้อมูลออก Serial: {output_data.strip()}")
        except Exception as e:
            print(f"Error ในการส่ง Serial: {e}")

    cv2.imshow("YOLO11 All-Object Serial Write", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        img_name = os.path.join(output_dir, f"capture_{img_counter}.png")
        cv2.imwrite(img_name, frame)
        print(f"บันทึกภาพ: {img_name}")
        img_counter += 1

cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close()