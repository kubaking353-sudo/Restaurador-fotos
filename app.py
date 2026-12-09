"""Prototipo de restauración de fotos con IA (Gradio).

Herramientas:
  1. Reparar: pinta sobre arañazos o manchas y LaMa los rellena.
  2. Mejorar: restaura rostros (GFPGAN) y sube resolución (Real-ESRGAN),
     con control de intensidad para no perder el carácter de la foto original.
"""

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HALF = DEVICE == "cuda"

_models = {}


# ---------- Carga perezosa de modelos ----------

def get_lama():
    if "lama" not in _models:
        from simple_lama_inpainting import SimpleLama
        _models["lama"] = SimpleLama()
    return _models["lama"]


def get_enhancer(scale):
    key = f"enh{scale}"
    if key not in _models:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from gfpgan import GFPGANer
        from realesrgan import RealESRGANer

        rrdb = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                       num_block=23, num_grow_ch=32, scale=4)
        bg = RealESRGANer(
            scale=4,
            model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            model=rrdb, tile=400, tile_pad=10, pre_pad=0, half=HALF,
        )
        _models[key] = GFPGANer(
            model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
            upscale=scale, arch="clean", channel_multiplier=2, bg_upsampler=bg,
        )
    return _models[key]


# ---------- Utilidades ----------

def blend(original, result, strength):
    """Mezcla resultado y original (edición no destructiva)."""
    original = original.resize(result.size, Image.LANCZOS)
    return Image.blend(original, result, strength)


def mask_from_editor(editor_value):
    """Extrae la máscara pintada del componente ImageEditor."""
    if editor_value is None or editor_value.get("background") is None:
        return None, None
    base = Image.fromarray(editor_value["background"]).convert("RGB")
    layers = editor_value.get("layers") or []
    if not layers:
        return base, None
    alpha = np.array(layers[0])[..., 3] > 0
    if not alpha.any():
        return base, None
    mask = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
    return base, mask


# ---------- Funciones de las pestañas ----------

def repair(editor_value, strength):
    base, mask = mask_from_editor(editor_value)
    if base is None:
        raise gr.Error("Sube una imagen primero.")
    if mask is None:
        raise gr.Error("Pinta con el pincel las zonas que quieres reparar.")
    result = get_lama()(base, mask)
    return base, blend(base, result, strength)


def enhance(image, scale, face_weight, strength):
    if image is None:
        raise gr.Error("Sube una imagen primero.")
    pil = Image.fromarray(image).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    _, _, out = get_enhancer(int(scale)).enhance(
        bgr, has_aligned=False, only_center_face=False,
        paste_back=True, weight=face_weight,
    )
    result = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    return pil, blend(pil, result, strength)


# ---------- Interfaz ----------

with gr.Blocks(title="Restaurador de fotos") as demo:
    gr.Markdown("# Restaurador de fotos con IA\nPrototipo: reparar, mejorar rostros y subir resolución.")

    with gr.Tab("Reparar daños"):
        editor = gr.ImageEditor(
            label="Pinta sobre arañazos o manchas",
            type="numpy", brush=gr.Brush(default_size=15, colors=["#ffffff"], color_mode="fixed"),
            sources=["upload"], transforms=[],
        )
        s1 = gr.Slider(0, 1, value=1.0, step=0.05, label="Intensidad")
        b1 = gr.Button("Reparar", variant="primary")
        with gr.Row():
            o1a = gr.Image(label="Antes")
            o1b = gr.Image(label="Después")
        b1.click(repair, [editor, s1], [o1a, o1b])

    with gr.Tab("Mejorar y ampliar"):
        inp = gr.Image(label="Foto", type="numpy")
        with gr.Row():
            scale = gr.Radio([2, 4], value=2, label="Ampliación (x)")
            fw = gr.Slider(0, 1, value=0.5, step=0.05,
                           label="Fidelidad del rostro (0 = más restaurado, 1 = más fiel al original)")
            s2 = gr.Slider(0, 1, value=1.0, step=0.05, label="Intensidad global")
        b2 = gr.Button("Mejorar", variant="primary")
        with gr.Row():
            o2a = gr.Image(label="Antes")
            o2b = gr.Image(label="Después")
        b2.click(enhance, [inp, scale, fw, s2], [o2a, o2b])

if __name__ == "__main__":
    demo.launch(share=True)
