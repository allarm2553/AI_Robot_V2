from ultralytics import YOLO
from pathlib import Path
import cv2

# โหลด model
model = YOLO("best.pt")

# ชื่อไฟล์ที่ต้องการทดสอบ
SOURCE_IMAGE = "dataset_captures/img_0164.jpg"

# ทดสอบกับภาพ
results = model.predict(
    source=SOURCE_IMAGE,
    conf=0.5,
    iou=0.45,
    save=True,
    show_labels=True,
    show_conf=True,
)

# แสดงผล — หา path จริงจาก save_dir
save_dir = Path(results[0].save_dir)
source_name = Path(SOURCE_IMAGE).name
saved_path = save_dir / source_name

print(f"Saved to: {saved_path}")

# ✅ แสดงภาพด้วย OpenCV แทน IPython.display
img = cv2.imread(str(saved_path))
cv2.imshow("Result", img)
cv2.waitKey(0)   # กด key ใดก็ได้เพื่อปิด
cv2.destroyAllWindows()