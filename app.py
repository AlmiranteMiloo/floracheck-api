import io
import time
import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

app = FastAPI(
    title="FloraCheck AI - Clasificador de Flores para Viveros",
    description="API de Deep Learning (MobileNetV2 optimizado en ONNX INT8) para catalogación automática de especies florales.",
    version="1.0.0"
)

# Cargar modelo ONNX Runtime (bajo consumo de RAM para Render Free)
MODEL_PATH = "modelo_flores_int8.onnx"
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

# Mismo orden alfabético exacto de torchvision.datasets.ImageFolder
CLASES_INFO = [
    {"id": "daisy", "nombre": "Margarita", "categoria": "Flores de Jardín", "cuidado": "Sol directo y riego moderado."},
    {"id": "dandelion", "nombre": "Diente de león", "categoria": "Flora Silvestre / Hierbas", "cuidado": "Revisar si corresponde a inventario ornamental."},
    {"id": "roses", "nombre": "Rosa", "categoria": "Flores de Corte Premium", "cuidado": "Mantener tallo hidratado y temperatura fresca."},
    {"id": "sunflowers", "nombre": "Girasol", "categoria": "Flores de Temporada", "cuidado": "Alta exposición solar y espacio amplio."},
    {"id": "tulips", "nombre": "Tulipán", "categoria": "Bulbos y Flores de Corte", "cuidado": "Ambiente fresco, evitar sol directo intenso."}
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocesar_imagen(image_bytes: bytes) -> np.ndarray:
    """Replica exactamente Resize(256) -> CenterCrop(224) -> Normalize(ImageNet)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Resize manteniendo proporción (lado menor = 256)
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(256 * h / w)
    else:
        new_h, new_w = 256, int(256 * w / h)
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # CenterCrop 224x224
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))

    # Normalización ImageNet y formato NCHW (1, 3, 224, 224)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - np.max(logits))
    return exps / np.sum(exps)


@app.get("/")
def root():
    return {
        "servicio": "FloraCheck AI",
        "estado": "activo",
        "probar_api": "/docs",
        "salud": "/health"
    }


@app.get("/health")
def health():
    return {"status": "ok", "modelo": MODEL_PATH, "version": "1.0.1"}


@app.post("/predict")
async def predict(file: UploadFile = File(..., description="Imagen JPG o PNG de la flor")):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Por favor sube un archivo de imagen válido (JPG o PNG).")

    try:
        image_bytes = await file.read()
        t0 = time.perf_counter()
        tensor = preprocesar_imagen(image_bytes)
        outputs = session.run(None, {INPUT_NAME: tensor})[0][0]
        probs = softmax(outputs)
        latencia_ms = round((time.perf_counter() - t0) * 1000, 2)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"No se pudo procesar la imagen: {str(e)}")

    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    info = CLASES_INFO[idx]

    nivel_confianza = "alta" if confianza >= 0.80 else ("media" if confianza >= 0.55 else "baja")
    mensaje_usuario = (
        f"Imagen identificada como {info['nombre']} con confianza {nivel_confianza} "
        f"({confianza * 100:.1f}%). Sugerencia: registrar en categoría '{info['categoria']}'."
    )
    if confianza < 0.55:
        mensaje_usuario += " Se recomienda revisión visual del operario."

    return {
        "especie_detectada": info["nombre"],
        "confianza_porcentaje": round(confianza * 100, 2),
        "categoria_inventario": info["categoria"],
        "recomendacion_cuidado": info["cuidado"],
        "mensaje_para_usuario": mensaje_usuario,
        "tiempo_inferencia_ms": latencia_ms
    }
