
import streamlit as st
import cv2
from PIL import Image
from ultralytics import YOLO
from pathlib import Path
import tempfile

st.set_page_config(
    page_title="PPE Compliance Detector",
    page_icon="🦺",
    layout="wide"
)

st.title("PPE Compliance Detection System")
st.write("AI-Based Personal Protective Equipment Detection")

MODEL_PATH = Path("best_model_baseline.pt")

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

if not MODEL_PATH.exists():
    st.error("Model file not found!")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader(
    "Upload Worker Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=400)

    if st.button("Detect PPE"):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "worker.jpg"
            image.save(image_path)

            results = model.predict(
                source=str(image_path),
                conf=0.25,
                verbose=False
            )

        result = results[0]
        plotted_image = cv2.cvtColor(
            result.plot(),
            cv2.COLOR_BGR2RGB
        )

        st.subheader("Detection Results")
        st.image(plotted_image, caption="PPE Detection Result", width=400)

        if len(result.boxes) > 0:
            st.subheader("Detected Objects")

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                st.write(
                    f"{class_name}: {confidence * 100:.2f}%"
                )
        else:
            st.warning("No objects detected.")
