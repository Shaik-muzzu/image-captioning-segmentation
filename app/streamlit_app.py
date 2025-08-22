import streamlit as st
from PIL import Image
from src.captioning import generate_caption
from src.segmentation import segment
from src.utils import load_image, resize_max, overlay_masks

st.set_page_config(page_title="Image Captioning + Segmentation", page_icon="🧠", layout="centered")
st.title("🧠 Image Captioning + Segmentation")
st.write("Upload an image, generate a caption with **BLIP**, and run **Mask R-CNN** for instance segmentation.")

uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg","jpeg","png"])

if uploaded is not None:
    img = load_image(uploaded.read())
    img = resize_max(img, max_side=1024)
    st.image(img, caption="Input Image", use_column_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔤 Generate Caption"):
            with st.spinner("Generating caption with BLIP..."):
                caption = generate_caption(img)
            st.success(caption)
    with col2:
        score_thresh = st.slider("Segmentation confidence", 0.10, 0.95, 0.50, 0.05)
        if st.button("🧩 Run Segmentation"):
            with st.spinner("Running Mask R-CNN..."):
                out = segment(img, score_thresh=score_thresh)
            st.write(f"Detections: {len(out['scores'])}")
            masks = out.get("masks", None)
            if masks is not None and getattr(masks, 'shape', [0])[0] > 0:
                import numpy as np
                masks_np = masks.squeeze(1).numpy() if getattr(masks, 'ndim', 0) == 4 else masks.numpy()
                over = overlay_masks(img, masks_np, alpha=0.4)
                st.image(over, caption="Overlayed Masks", use_column_width=True)
            else:
                st.info("No masks above the threshold.")
            if out['scores']:
                rows = [f"{cls}: {score:.2f}" for cls, score in zip(out['classes'], out['scores'])]
                st.write("\n".join(rows))
else:
    st.info("👆 Upload an image to start.")
