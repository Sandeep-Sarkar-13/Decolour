import base64
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import io


# ===============================
# ANALYSIS FUNCTION
# ===============================

def analyze_rice_field_discoloration(
    img: np.ndarray,
    vis_output_path: Optional[str] = None,
    min_region_area: int = 500,
    field_area_m2: float = None,
    gsd_m: float = None
):
    if img is None:
        raise ValueError("Input image is None")

    max_dim = 1500
    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    healthy_lower = np.array([25, 40, 40])
    healthy_upper = np.array([90, 255, 255])

    stressed_yellow_lower = np.array([15, 40, 40])
    stressed_yellow_upper = np.array([35, 255, 255])

    stressed_brown_lower = np.array([5, 30, 30])
    stressed_brown_upper = np.array([20, 255, 200])

    healthy_mask = cv2.inRange(hsv, healthy_lower, healthy_upper)

    stressed_yellow_mask = cv2.inRange(hsv, stressed_yellow_lower, stressed_yellow_upper)
    stressed_brown_mask = cv2.inRange(hsv, stressed_brown_lower, stressed_brown_upper)
    stressed_mask = cv2.bitwise_or(stressed_yellow_mask, stressed_brown_mask)

    vegetation_mask = cv2.bitwise_or(healthy_mask, stressed_mask)
    empty_mask = cv2.bitwise_not(vegetation_mask)

    kernel = np.ones((5, 5), np.uint8)

    healthy_mask = cv2.morphologyEx(healthy_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    stressed_mask = cv2.morphologyEx(stressed_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    empty_mask = cv2.morphologyEx(empty_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    total_pixels = h * w
    healthy_pixels = cv2.countNonZero(healthy_mask)
    stressed_pixels = cv2.countNonZero(stressed_mask)
    empty_pixels = cv2.countNonZero(empty_mask)

    overlap = cv2.bitwise_and(healthy_mask, stressed_mask)
    if cv2.countNonZero(overlap) > 0:
        stressed_mask = cv2.bitwise_and(stressed_mask, cv2.bitwise_not(overlap))
        stressed_pixels = cv2.countNonZero(stressed_mask)

    vegetation_mask = cv2.bitwise_or(healthy_mask, stressed_mask)
    empty_mask = cv2.bitwise_not(vegetation_mask)
    empty_pixels = cv2.countNonZero(empty_mask)

    stats = {
        "total_pixels": round(float(total_pixels), 2),
        "healthy_pixels": round(float(healthy_pixels), 2),
        "stressed_pixels": round(float(stressed_pixels), 2),
        "empty_pixels": round(float(empty_pixels), 2),
        "healthy_percent": round((100 * healthy_pixels / total_pixels), 2) if total_pixels > 0 else 0.0,
        "stressed_percent": round((100 * stressed_pixels / total_pixels), 2) if total_pixels > 0 else 0.0,
        "empty_percent": round((100 * empty_pixels / total_pixels), 2) if total_pixels > 0 else 0.0,
    }

    if gsd_m is not None:
        pixel_area_m2 = gsd_m * gsd_m
        stats["healthy_area_m2"] = float(healthy_pixels * pixel_area_m2)
        stats["stressed_area_m2"] = float(stressed_pixels * pixel_area_m2)
        stats["empty_area_m2"] = float(empty_pixels * pixel_area_m2)

    elif field_area_m2 is not None:
        stats["healthy_area_m2"] = float((healthy_pixels / total_pixels) * field_area_m2)
        stats["stressed_area_m2"] = float((stressed_pixels / total_pixels) * field_area_m2)
        stats["empty_area_m2"] = float((empty_pixels / total_pixels) * field_area_m2)

    color_healthy = (0, 255, 0)
    color_stressed = (0, 0, 255)
    color_empty = (255, 0, 0)

    class_img = np.zeros_like(img)
    class_img[healthy_mask > 0] = color_healthy
    class_img[stressed_mask > 0] = color_stressed
    class_img[empty_mask > 0] = color_empty

    overlay = cv2.addWeighted(img, 0.6, class_img, 0.4, 0)

    def draw_contours(mask, draw_img, color, label):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_region_area:
                continue
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            cv2.rectangle(draw_img, (x, y), (x + w_box, y + h_box), color, 2)
            cv2.putText(draw_img, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    draw_contours(stressed_mask, overlay, (0, 0, 255), "STRESSED")
    draw_contours(empty_mask, overlay, (255, 0, 0), "EMPTY")

    if vis_output_path is not None:
        cv2.imwrite(vis_output_path, overlay)

    return stats, overlay


# ===============================
# FASTAPI APP
# ===============================

app = FastAPI(
    title="Rice Field Discoloration API",
    description="Analyze rice field discoloration from an image and return stats + overlay.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    field_area_m2: Optional[float] = Form(None),
    gsd_m: Optional[float] = Form(None),
):
    try:
        file_bytes = await file.read()
        np_arr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image.")

        stats, overlay = analyze_rice_field_discoloration(
            img,
            vis_output_path=None,
            field_area_m2=field_area_m2,
            gsd_m=gsd_m,
        )

        ok, buffer = cv2.imencode(".jpg", overlay)
        if not ok:
            raise HTTPException(status_code=500, detail="Overlay encoding failed")

        stream = io.BytesIO(buffer.tobytes())

        return StreamingResponse(
            stream,
            media_type="image/jpeg",
            headers={
                "X-Healthy-Percent": str(stats["healthy_percent"]),
                "X-Stressed-Percent": str(stats["stressed_percent"]),
                "X-Empty-Percent": str(stats["empty_percent"]),
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
