import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np

# ==========================================
# 1. PYTORCH CAPTIONING (Original)
# ==========================================
model_name = "nlpconnect/vit-gpt2-image-captioning"

# Load PyTorch Model
try:
    caption_model = VisionEncoderDecoderModel.from_pretrained(model_name)
    feature_extractor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    caption_model.to(device)
except Exception as e:
    print(f"Error loading PyTorch model: {e}")

gen_kwargs = {"max_length": 16, "num_beams": 4}

def generate_caption(image):
    try:
        if image is None:
            return "Please upload an image."
            
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")

        pixel_values = feature_extractor(images=[image], return_tensors="pt").pixel_values.to(device)
        
        with torch.no_grad():
            output_ids = caption_model.generate(pixel_values, **gen_kwargs)

        caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()
    except Exception as e:
        return f"Error: {str(e)}"

# ==========================================
# 2. TENSORFLOW OBJECT DETECTION (New)
# ==========================================
# Loading SSD MobileNet V2 from TensorFlow Hub
TF_MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"

print("Loading TensorFlow Model...")
try:
    detector_model = hub.load(TF_MODEL_URL)
    print("TensorFlow Model Loaded!")
except Exception as e:
    print(f"Error loading TF model: {e}")
    detector_model = None

def detect_objects(image):
    if detector_model is None:
        return image, "Error: TensorFlow model not loaded."
    
    try:
        if image is None:
            return None, "Please upload an image."

        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")
        
        # Convert image to tensor
        image_np = np.array(image)
        input_tensor = tf.convert_to_tensor(image_np)
        input_tensor = input_tensor[tf.newaxis, ...]

        # Run Inference
        detections = detector_model(input_tensor)

        # Process Results
        boxes = detections['detection_boxes'][0].numpy()
        scores = detections['detection_scores'][0].numpy()
        classes = detections['detection_classes'][0].numpy().astype(int)

        # Draw Boxes
        draw = ImageDraw.Draw(image)
        width, height = image.size
        threshold = 0.5
        found = False
        
        for i in range(len(scores)):
            if scores[i] >= threshold:
                found = True
                ymin, xmin, ymax, xmax = boxes[i]
                left, right, top, bottom = xmin * width, xmax * width, ymin * height, ymax * height
                
                draw.rectangle([(left, top), (right, bottom)], outline="#00FF00", width=4)
                label = f"Class {classes[i]}: {int(scores[i]*100)}%"
                draw.text((left, top), label, fill="#00FF00")

        status = "Objects detected!" if found else "No objects detected above threshold."
        return image, status

    except Exception as e:
        return image, f"Error during detection: {str(e)}"

# ==========================================
# 3. GRADIO 5.49.1 INTERFACE
# ==========================================
# Using gr.Blocks which is the standard for complex apps in Gradio 5
with gr.Blocks(title="AI Vision Suite", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🖼️ AI Vision Suite")
    gr.Markdown(f"Running on **Gradio {gr.__version__}** | Combined **PyTorch** & **TensorFlow** Pipeline")
    
    with gr.Tabs():
        # Tab 1: Captioning
        with gr.TabItem("📝 Image Captioning"):
            with gr.Row():
                with gr.Column():
                    input_img_cap = gr.Image(type="pil", label="Input Image")
                    btn_cap = gr.Button("Generate Caption", variant="primary")
                with gr.Column():
                    output_text_cap = gr.Textbox(label="Prediction")
            
            btn_cap.click(fn=generate_caption, inputs=input_img_cap, outputs=output_text_cap)
            
        # Tab 2: Detection
        with gr.TabItem("🔍 Object Detection"):
            with gr.Row():
                with gr.Column():
                    input_img_det = gr.Image(type="pil", label="Input Image")
                    btn_det = gr.Button("Detect Objects", variant="primary")
                with gr.Column():
                    output_img_det = gr.Image(type="pil", label="Detected Objects")
                    output_status_det = gr.Textbox(label="Status")
            
            btn_det.click(fn=detect_objects, inputs=input_img_det, outputs=[output_img_det, output_status_det])

if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0")