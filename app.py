import glob
import os
import sys

# Enable MPS fallback for operations not supported on MPS (like bicubic interpolation)
# This must be set BEFORE importing torch
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import tempfile

# Try to import ImageSlider, fallback to regular Image if not available (Python 3.9 compatibility)
# Note: gradio_imageslider uses Python 3.10+ syntax, so we need to handle import carefully
HAS_IMAGE_SLIDER = False
ImageSlider = None

# Use importlib to safely attempt import without triggering module-level code execution issues
if sys.version_info >= (3, 10):
    try:
        from gradio_imageslider import ImageSlider
        HAS_IMAGE_SLIDER = True
    except (ImportError, TypeError, SyntaxError):
        pass
else:
    # Python 3.9 doesn't support the | syntax used in gradio_imageslider
    # Skip import to avoid TypeError
    pass

from depth_anything_v2.dpt import DepthAnythingV2

css = """
#img-display-container {
    max-height: 100vh;
}
#img-display-input {
    max-height: 80vh;
}
#img-display-output {
    max-height: 80vh;
}
#download {
    height: 62px;
}
"""
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}
encoder = 'vits'
model = DepthAnythingV2(**model_configs[encoder])
state_dict = torch.load(f'checkpoints/depth_anything_v2_{encoder}.pth', map_location="cpu")
model.load_state_dict(state_dict)
model = model.to(DEVICE).eval()

title = "# Depth Anything V2"
description = """Official demo for **Depth Anything V2**.
Please refer to our [paper](https://arxiv.org/abs/2406.09414), [project page](https://depth-anything-v2.github.io), or [github](https://github.com/DepthAnything/Depth-Anything-V2) for more details."""

def predict_depth(image):
    return model.infer_image(image)

def add_depth_values_overlay(image, depth_map, depth_min, depth_max):
    """在深度圖上添加數值標籤"""
    # Convert to PIL Image for drawing (ensure RGB mode)
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
    
    img_pil = Image.fromarray(image).convert('RGB')
    draw = ImageDraw.Draw(img_pil)
    
    # Try to load a larger font for better visibility
    font_size = 16
    try:
        # Try to use a system font
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", font_size)
            except:
                font = ImageFont.load_default()
    
    h, w = depth_map.shape
    # Create a grid for displaying values (adjust based on image size)
    grid_size = max(15, min(h, w) // 8)  # More visible grid
    
    for y in range(grid_size, h - grid_size, grid_size):
        for x in range(grid_size, w - grid_size, grid_size):
            # Get depth value at this point
            depth_val = depth_map[y, x]
            
            # Normalize depth value to 0-1 range
            if depth_max > depth_min:
                normalized_val = (depth_val - depth_min) / (depth_max - depth_min)
            else:
                normalized_val = 0.5
            
            # Format the value (show 3 decimal places for 0-1 range)
            value_text = f"{normalized_val:.3f}"
            
            # Always use high contrast colors for better visibility
            text_color = (255, 255, 255)  # White text
            bg_fill = (0, 0, 0)  # Black background
            
            # Get text bounding box (compatible with older PIL versions)
            try:
                bbox = draw.textbbox((x, y), value_text, font=font)
            except AttributeError:
                # Fallback for older PIL versions
                try:
                    text_size = draw.textsize(value_text, font=font)
                    bbox = (x, y, x + text_size[0], y + text_size[1])
                except:
                    # Ultimate fallback
                    bbox = (x, y, x + 50, y + 20)
            
            padding = 4
            # Draw semi-transparent black background for text readability
            draw.rectangle(
                [bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding],
                fill=bg_fill,
                outline=None
            )
            
            # Draw the text with white color for maximum contrast
            draw.text((x, y), value_text, fill=text_color, font=font)
    
    return np.array(img_pil)

with gr.Blocks(css=css) as demo:
    gr.Markdown(title)
    gr.Markdown(description)
    gr.Markdown("### Depth Prediction demo")

    with gr.Row():
        input_image = gr.Image(label="Input Image", type='numpy', elem_id='img-display-input')
        if HAS_IMAGE_SLIDER:
            depth_image_slider = ImageSlider(label="Depth Map with Slider View", elem_id='img-display-output', position=0.5)
        else:
            depth_image_slider = gr.Image(label="Depth Map", elem_id='img-display-output')
    submit = gr.Button(value="Compute Depth")
    gray_depth_file = gr.File(label="Grayscale depth map", elem_id="download",)
    raw_file = gr.File(label="16-bit raw output (can be considered as disparity)", elem_id="download",)
    depth_with_values_file = gr.File(label="Depth map with values overlay", elem_id="download",)

    cmap = matplotlib.colormaps.get_cmap('Spectral_r')

    def on_submit(image):
        original_image = image.copy()

        h, w = image.shape[:2]

        depth = predict_depth(image[:, :, ::-1])
        
        # Store original depth values for overlay
        depth_min, depth_max = depth.min(), depth.max()

        raw_depth = Image.fromarray(depth.astype('uint16'))
        tmp_raw_depth = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        raw_depth.save(tmp_raw_depth.name)

        depth_normalized = (depth - depth_min) / (depth_max - depth_min) * 255.0
        depth_normalized = depth_normalized.astype(np.uint8)
        colored_depth = (cmap(depth_normalized)[:, :, :3] * 255).astype(np.uint8)
        
        # Create depth map with values overlay
        depth_with_values = add_depth_values_overlay(colored_depth.copy(), depth, depth_min, depth_max)
        depth_with_values_img = Image.fromarray(depth_with_values)
        tmp_depth_with_values = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        depth_with_values_img.save(tmp_depth_with_values.name)

        gray_depth = Image.fromarray(depth_normalized)
        tmp_gray_depth = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        gray_depth.save(tmp_gray_depth.name)

        if HAS_IMAGE_SLIDER:
            return [(original_image, colored_depth), tmp_gray_depth.name, tmp_raw_depth.name, tmp_depth_with_values.name]
        else:
            return [colored_depth, tmp_gray_depth.name, tmp_raw_depth.name, tmp_depth_with_values.name]

    submit.click(on_submit, inputs=[input_image], outputs=[depth_image_slider, gray_depth_file, raw_file, depth_with_values_file])

    example_files = glob.glob('assets/examples/*')
    examples = gr.Examples(examples=example_files, inputs=[input_image], outputs=[depth_image_slider, gray_depth_file, raw_file, depth_with_values_file], fn=on_submit)


if __name__ == '__main__':
    try:
        demo.queue().launch(share=False, server_name='127.0.0.1', server_port=7860)
    except ValueError:
        # Fallback if localhost is not accessible
        demo.queue().launch(share=False)