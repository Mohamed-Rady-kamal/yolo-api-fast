from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()

# تحميل الموديل مرة واحدة
model = YOLO("best.pt")

@app.get("/")
def home():
    return {"message": "YOLO Detection API Running"}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):

    contents = await file.read()

    # تحويل الصورة إلى numpy
    npimg = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # تشغيل الموديل
    results = model(frame, conf=0.5)

    detections = []

    for r in results:
        boxes = r.boxes
        for box in boxes:

            cls_id = int(box.cls[0])
            name = model.names[cls_id]

            conf = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "object": name,
                "confidence": conf,
                "box": [x1, y1, x2, y2]
            })

    return {"detections": detections}