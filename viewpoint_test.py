from ultralytics import YOLO
from pathlib import Path

model = YOLO("runs/detect/PPE_Results/first_training-2/weights/best.pt")

viewpoints = ["front", "side", "distant", "top"]
classes = ["human", "helmet", "vest", "gloves", "boots"]

for view in viewpoints:
    folder = Path("viewpoint_tests") / view

    print(f"\n========== {view.upper()} VIEW ==========")

    results = model.predict(
        source=str(folder),
        conf=0.25,
        save=True,
        project="runs/detect",
        name=f"viewpoint_{view}",
        exist_ok=True
    )

    for result in results:
        detected = {}

        for box in result.boxes:
            class_id = int(box.cls[0])
            name = model.names[class_id]
            confidence = float(box.conf[0])

            if name not in detected or confidence > detected[name]:
                detected[name] = confidence

        print(f"\nImage: {Path(result.path).name}")

        for item in classes:
            if item in detected:
                print(f"{item.capitalize()}: {detected[item] * 100:.0f}% Detected")
            else:
                print(f"{item.capitalize()}: Not Detected")

print("\n========== VIEWPOINT TEST COMPLETE ==========")