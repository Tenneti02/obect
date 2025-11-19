from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import torch
from PIL import Image
import gradio as gr

model_name = "nlpconnect/vit-gpt2-image-captioning"

model = VisionEncoderDecoderModel.from_pretrained(model_name)
feature_extractor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

gen_kwargs = {"max_length": 16, "num_beams": 4}

def generate_caption(image):
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image)

        image = image.convert("RGB")

        pixel_values = feature_extractor(images=[image], return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            output_ids = model.generate(pixel_values, **gen_kwargs)

        caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()

    except Exception as e:
        return f"Error: {str(e)}"

iface = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="pil"),
    outputs=gr.Textbox(label="Generated Caption"),
    title="Image Captioning App",
    description="Upload an image and the model will generate a caption.",
    examples=["sample_images/sample_image.jpg"]
)

if __name__ == "__main__":
    iface.launch(share=True, server_name="0.0.0.0")
