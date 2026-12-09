"""Prototipo de restauración de fotos con IA (Gradio + spandrel).

Herramientas:
  1. Reparar: pinta sobre arañazos o manchas y LaMa los rellena.
  2. Mejorar y ampliar: Real-ESRGAN sube resolución y limpia la imagen,
     con control de intensidad (mezcla con el original).
"""

import gradio as gr
import numpy as np
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SIDE = 1200  # límite del lado mayor de entrada, para no agotar la memoria

ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

_models = {}


# ---------- Carga perezosa de modelos ----------

def get_lama():
    if "lama" not in _models:
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as e:
            raise gr.Error(
                "Falta simple-lama-inpainting. Instálalo con: "
                "pip install --no-deps simple-lama-inpainting fire"
            ) from e
        _models["lama"] = SimpleLama()
    return _models["lama"]


def get_esrgan():
    if "esrgan" not in _models:
        from spandrel import ModelLoader
        state = torch.hub.load_state_dict_from_url(ESRGAN_URL, map_location="cpu", progress=True)
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]
        model = ModelLoader().load_from_state_dict(state)
        model.to(DEVICE).eval()
        _models["esrgan"] = model
    return _models["esrgan"]


# ---------- Utilidades ----------

def blend(original, result, strength):
    """Mezcla resultado y original (edición no destructiva)."""
    original = original.resize(result.size, Image.LANCZOS)
    return Image.blend(original, result, strength)


def limit_size(img):
    w, h = img.size
    m = max(w, h)
    if m <= MAX_SIDE:
        return img
    k = MAX_SIDE / m
    return img.resize((int(w * k), int(h * k)), Image.LANCZOS)


def run_tiled(model, tensor, tile=256, pad=16):
    """Procesa la imagen por bloques para ahorrar memoria de GPU."""
    scale = model.scale
    _, _, h, w = tensor.shape
    out = torch.zeros(1, 3, h * scale, w * scale)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y1, x1 = min(y + tile, h), min(x + tile, w)
            py0, py1 = max(y - pad, 0), min(y1 + pad, h)
            px0, px1 = max(x - pad, 0), min(x1 + pad, w)
            patch = tensor[:, :, py0:py1, px0:px1].to(DEVICE)
            with torch.no_grad():
                o = model(patch).cpu()
            oy0, ox0 = (y - py0) * scale, (x - px0) * scale
            out[:, :, y * scale:y1 * scale, x * scale:x1 * scale] = \
                o[:, :, oy0:oy0 + (y1 - y) * scale, ox0:ox0 + (x1 - x) * scale]
    return out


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


def enhance(image, strength):
    if image is None:
        raise gr.Error("Sube una imagen primero.")
    pil = limit_size(Image.fromarray(image).convert("RGB"))
    model = get_esrgan()
    arr = np.asarray(pil).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    out = run_tiled(model, tensor)
    out = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    result = Image.fromarray((out * 255).round().astype(np.uint8))
    return pil, blend(pil, result, strength)


# ---------- Interfaz ----------

with gr.Blocks(title="Restaurador de fotos") as demo:
    gr.Markdown("# Restaurador de fotos con IA\nPrototipo: reparar daños y mejorar/ampliar.")

    with gr.Tab("Reparar daños"):
        editor = gr.ImageEditor(
            label="Pinta sobre arañazos o manchas",
            type="numpy",
            brush=gr.Brush(default_size=15, colors=["#ffffff"], color_mode="fixed"),
            sources=["upload"],
            transforms=[],
        )
        s1 = gr.Slider(0, 1, value=1.0, step=0.05, label="Intensidad")
        b1 = gr.Button("Reparar", variant="primary")
        with gr.Row():
            o1a = gr.Image(label="Antes")
            o1b = gr.Image(label="Después")
        b1.click(repair, [editor, s1], [o1a, o1b])

    with gr.Tab("Mejorar y ampliar (x4)"):
        inp = gr.Image(label="Foto", type="numpy")
        s2 = gr.Slider(0, 1, value=1.0, step=0.05, label="Intensidad")
        b2 = gr.Button("Mejorar", variant="primary")
        with gr.Row():
            o2a = gr.Image(label="Antes")
            o2b = gr.Image(label="Después")
        b2.click(enhance, [inp, s2], [o2a, o2b])

if __name__ == "__main__":
    demo.launch(share=True)
