import os
import gradio as gr
from ultralytics import YOLO
import PIL.Image as Image

MODEL_PATH = os.getenv("MODEL_PATH", r"C:\Users\user\Downloads\MLOPS\best.onnx")
model = YOLO(MODEL_PATH, task="detect")

def predict_image(img, conf_threshold):
    if img is None:
        return None
    results = model.predict(source=img, conf=conf_threshold, stream=False)
    res_plotted = results[0].plot()             # BGR numpy
    return Image.fromarray(res_plotted[:, :, ::-1])  # RGB PIL

with gr.Blocks(title="Weapon Detection") as demo:
    gr.Markdown("# 🛡️ Weapon Detection (Upload Image)")
    conf_slider = gr.Slider(0.0, 1.0, value=0.5, label="Confidence Threshold")

    with gr.Row():
        input_img = gr.Image(type="pil", label="Upload Image")
        output_img = gr.Image(type="pil", label="Detections")

    gr.Button("Detect").click(predict_image, [input_img, conf_slider], output_img)

demo.launch(server_name="127.0.0.1", server_port=7860)