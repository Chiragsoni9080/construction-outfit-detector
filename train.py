
from pathlib import Path
from ultralytics import YOLO

# Dataset location
BASE_DIR = Path(__file__).resolve().parent

DATA_YAML = (
    BASE_DIR
    / "dataset Extract"
    / "Construction PPE Detection.v1i.yolov8"
    / "data.yaml"
)

# Check dataset path
if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

print("Dataset found:", DATA_YAML)

# Load pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Train model
results = model.train(
    data=str(DATA_YAML),
    epochs=15,       # Initial test training
    imgsz=416,
    batch=4,
    workers=0,
    device="cpu",
    project="PPE_Results",
    name="first_training"
)

print("Training completed!")
