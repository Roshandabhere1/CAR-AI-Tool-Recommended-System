from ultralytics import YOLO
import cv2
import numpy as np
import base64
import os

# Load the custom-trained YOLOv8 model
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modal", "best.pt")
model = YOLO(MODEL_PATH)

def analyze_image(image_bytes: bytes):
    """
    Analyzes an image to detect damaged regions using the YOLOv8 model.
    Returns:
        detections (list): List of detected classes (strings).
        annotated_image_b64 (str): Base64-encoded string of the annotated image.
    """
    # Convert image bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image provided")

    # Run inference
    results = model(img)
    result = results[0] # Get the first result (since we pass one image)

    # Extract detected classes
    detections = []
    if result.boxes:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]
            detections.append(class_name)

    # Render image with bounding boxes
    annotated_img = result.plot()
    
    # Convert annotated image back to base64
    _, buffer = cv2.imencode('.jpg', annotated_img)
    annotated_image_b64 = base64.b64encode(buffer).decode('utf-8')

    return detections, annotated_image_b64
