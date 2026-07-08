import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page configuration
st.set_page_config(
    page_title="AI Object Detection",
    page_icon="🎯",
    layout="centered"
)

st.title("🎯 AI Object Detection using YOLOv8")
st.write("Upload an image to detect objects using YOLOv8.")

# Load YOLO model
model = YOLO("yolov8n.pt")

# Upload image
uploaded_file = st.file_uploader(
    "📤 Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    image_np = np.array(image)

    # Run detection
    results = model(image_np)

    # Draw detections
    detected_image = results[0].plot()

    st.subheader("Detected Objects")
    st.image(detected_image, use_container_width=True)

    st.subheader("Detected Labels")

    names = model.names
    boxes = results[0].boxes

    if len(boxes) > 0:
        detected = []

        for box in boxes:
            cls = int(box.cls[0])
            detected.append(names[cls])

        detected = list(set(detected))

        for obj in detected:
            st.success(obj)
    else:
        st.warning("No objects detected.")

st.divider()
st.caption("Developed using Python • Streamlit • YOLOv8")