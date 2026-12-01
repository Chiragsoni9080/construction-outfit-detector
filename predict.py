
from ultralytics import YOLO

model = YOLO("runs/detect/PPE_Results/first_training-2/weights/best.pt")

image_path = "test_images/worker.jpg"

results = model.predict(
    source=image_path,
    conf=0.25,
    save=True
)

print("\n===== PPE DETECTION REPORT =====")

detected = {}

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        if class_name not in detected or confidence > detected[class_name]:
            detected[class_name] = confidence

for item in ["human", "helmet", "vest", "gloves", "boots"]:
    if item in detected:
        print(f"{item.capitalize()}: {detected[item] * 100:.0f}% Detected")
    else:
        print(f"{item.capitalize()}: Not Detected")

print("\n===== REPORT COMPLETE =====")
