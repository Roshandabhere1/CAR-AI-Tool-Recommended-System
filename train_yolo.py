"""
YOLOv8 Training Pipeline
Transfer Learning + Hyperparameter tuning + Early Stopping
"""

from ultralytics import YOLO
import torch
import os

# ---------------------------------------------------
# 1️⃣ DEVICE SETUP
# ---------------------------------------------------

print("\nChecking CUDA availability...")

if torch.cuda.is_available():
    device = 0
    print("GPU detected:", torch.cuda.get_device_name(0))
else:
    device = "cpu"
    print("Running on CPU")

# ---------------------------------------------------
# 2️⃣ PATH CONFIG
# ---------------------------------------------------

DATASET_PATH = "/home/roshan/Desktop/Machine Test /dataset/data.yaml"
PROJECT_NAME = "runs"
MODEL_NAME = "crowd_model"

# ---------------------------------------------------
# 3️⃣ LOAD PRETRAINED MODEL
# ---------------------------------------------------

print("\nLoading pretrained YOLOv8 model...")
model = YOLO("yolov8s.pt")   # better accuracy than yolov8n

# ---------------------------------------------------
# 4️⃣ STAGE 1 TRAINING (TRANSFER LEARNING)
# ---------------------------------------------------

print("\nStarting Stage-1 Training (freeze backbone)")

results_stage1 = model.train(
    data=DATASET_PATH,
    epochs=30,
    imgsz=640,
    batch=8,
    device=device,
    freeze=10,               # freeze backbone layers
    optimizer="AdamW",
    lr0=0.001,
    weight_decay=0.0005,
    warmup_epochs=3,
    mosaic=1.0,
    mixup=0.1,
    patience=10,
    project=PROJECT_NAME,
    name=MODEL_NAME + "_stage1"
)

# ---------------------------------------------------
# 5️⃣ GET BEST MODEL PATH AUTOMATICALLY
# ---------------------------------------------------

stage1_dir = results_stage1.save_dir
stage1_model_path = os.path.join(stage1_dir, "weights", "best.pt")

print("\nStage-1 best model path:")
print(stage1_model_path)

if not os.path.exists(stage1_model_path):
    raise FileNotFoundError(f"Stage1 model not found: {stage1_model_path}")

# Load best stage1 model
model = YOLO(stage1_model_path)

# ---------------------------------------------------
# 6️⃣ STAGE 2 TRAINING (FULL NETWORK FINE TUNING)
# ---------------------------------------------------

print("\nStarting Stage-2 Training (full network fine tuning)")

results_stage2 = model.train(
    data=DATASET_PATH,
    epochs=50,
    imgsz=640,
    batch=8,
    device=device,
    optimizer="AdamW",
    lr0=0.0005,
    weight_decay=0.0005,
    warmup_epochs=3,
    mosaic=0.5,
    mixup=0.1,
    patience=15,
    project=PROJECT_NAME,
    name=MODEL_NAME + "_final"
)

# ---------------------------------------------------
# 7️⃣ VALIDATION
# ---------------------------------------------------

print("\nRunning validation...")

model.val(device=device)

# ---------------------------------------------------
# 8️⃣ BEST FINAL MODEL
# ---------------------------------------------------

stage2_dir = results_stage2.save_dir
best_model = os.path.join(stage2_dir, "weights", "best.pt")

print("\nTraining completed successfully!")
print("Best model saved at:")
print(best_model)

# ---------------------------------------------------
# 9️⃣ OPTIONAL TEST INFERENCE
# ---------------------------------------------------

# Example usage
# results = model.predict("test.jpg", conf=0.25, device=device, show=True)

print("\nPipeline finished.")
