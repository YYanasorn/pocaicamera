import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
import io

st.markdown("""
<style>
/* Increase the font size of the delta metric */
div[data-testid="stMetricDelta"] > div {
    font-size: 1.5rem; /* Adjust this value to your liking */
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

def detect_and_number_by_row(image_bytes: bytes, model: YOLO):
    """
    Detects objects in an image using the correct BGR format, sorts them
    row-by-row, and draws numbered blue rectangles.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(image_bgr)

    if not results[0].boxes:
        return image_bgr, 0, 0

    boxes = results[0].boxes.cpu().numpy().data
    sorted_by_y = sorted(boxes, key=lambda box: box[1])

    rows = []
    if sorted_by_y:
        current_row = [sorted_by_y[0]]
        num_boxes_for_avg = min(len(sorted_by_y), 10)
        avg_height = np.mean([b[3] - b[1] for b in sorted_by_y[:num_boxes_for_avg]])
        y_tolerance = avg_height * 0.5

        for box in sorted_by_y[1:]:
            if abs(box[1] - current_row[0][1]) < y_tolerance:
                current_row.append(box)
            else:
                rows.append(sorted(current_row, key=lambda b: b[0]))
                current_row = [box]
        rows.append(sorted(current_row, key=lambda b: b[0]))

    final_sorted_boxes = [box for row in rows for box in row]

    for i, box_coords in enumerate(final_sorted_boxes, start=1):
        x1, y1, x2, y2 = map(int, box_coords[:4])
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 0, 0), 2)
        text = str(i)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_thickness = 2
        text_color = (255, 255, 255)
        bg_color = (255, 0, 0)
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        cv2.rectangle(image_bgr, (x1, y1 - text_h - 10), (x1 + text_w, y1 - 10), bg_color, -1)
        cv2.putText(image_bgr, text, (x1, y1 - 10), font, font_scale, text_color, font_thickness)

    return image_bgr, len(final_sorted_boxes), len(rows)

st.set_page_config(page_title="Object Detection App", layout="wide")

with st.sidebar:
    st.title("⚙️ Controls & Results")
    st.write("Upload an image, set a target count, and run the detection.")

    setpoint = st.number_input(
        label="Enter Your Setpoint",
        min_value=0,
        value=190,
        step=1,
        help="Enter the target number of objects you expect to find."
    )

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if 'processed_image' not in st.session_state:
        st.session_state.processed_image = None
        st.session_state.object_count = 0
        st.session_state.tolerance = 0

    if st.button("Detect Objects", use_container_width=True, disabled=uploaded_file is None):
        with st.spinner("AI is processing the image..."):
            image_bytes = uploaded_file.getvalue()
            model = YOLO("chessesStick.pt")
            processed_image_bgr, object_count, _ = detect_and_number_by_row(image_bytes, model)

            tolerance = object_count - setpoint

            st.session_state.processed_image = processed_image_bgr
            st.session_state.object_count = object_count
            st.session_state.tolerance = tolerance

    if st.session_state.processed_image is not None:
        st.divider()
        st.subheader("📊 Detection Results")

        st.metric(
            label="Total Objects Detected",
            value=st.session_state.object_count,
            delta=st.session_state.tolerance,
            help="The small number shows the difference from your setpoint. Green is at or above setpoint, Red is below."
        )

        st.metric("Your Setpoint", setpoint)

        _, buf = cv2.imencode(".png", st.session_state.processed_image)
        st.download_button(
            label="Download Processed Image",
            data=buf.tobytes(),
            file_name="processed_image.png",
            mime="image/png",
            use_container_width=True
        )

# --- Main Page Display ---
st.title("🖼️ Processed Image")

if st.session_state.processed_image is None:
    st.info("Upload an image and click 'Detect Objects' in the sidebar to see the result here.")
else:
    processed_image_rgb = cv2.cvtColor(st.session_state.processed_image, cv2.COLOR_BGR2RGB)
    
    # --- KEY CHANGE: Set a specific width instead of using the full column width ---
    st.image(processed_image_rgb, width=600) # You can change 1000 to any size you prefer