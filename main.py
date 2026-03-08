from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import cv2
import numpy as np
from fastapi.responses import StreamingResponse
import io

app = FastAPI()

model = YOLO("best.pt")

@app.get("/")
def home():
    return {"message": "YOLO Detection API Running"}

@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...)):

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # تشغيل الموديل
    results = model(frame, conf=0.5)

    # نسخ الصورة للرسم
    annotated_frame = frame.copy()

    # رسم كل الـboxes يدويًا
    for r in results:
        for box, conf, cls in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]
            confidence = float(conf)

            # رسم مستطيل حول الجسم
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # إضافة اسم object ونسبة الثقة
            cv2.putText(
                annotated_frame,
                f"{label} {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    # تحويل الصورة للصيغة JPEG
    _, buffer = cv2.imencode('.jpg', annotated_frame)
    io_buf = io.BytesIO(buffer)

    return StreamingResponse(io_buf, media_type="image/jpeg")
