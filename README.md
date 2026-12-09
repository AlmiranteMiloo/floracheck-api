# FloraCheck AI — API de Clasificación de Flores

API de Deep Learning desplegada en Render con FastAPI y ONNX Runtime. Clasifica fotografías de flores en 5 especies (**Margarita, Diente de león, Rosa, Girasol y Tulipán**) para agilizar la catalogación de inventario en viveros.

## Endpoints disponibles

- `GET /health`: Verifica que el servicio y el modelo ONNX estén activos (`{"status": "ok"}`).
- `POST /predict`: Recibe una fotografía en formato **JPG o PNG** (`multipart/form-data`, campo `file`), aplica el preprocesamiento de entrenamiento (`Resize 256 -> CenterCrop 224 -> RGB -> Normalización ImageNet`) y devuelve la especie detectada, porcentaje de confianza, categoría de inventario y recomendación en lenguaje claro.
- `GET /docs`: Interfaz interactiva Swagger UI para probar el modelo desde el navegador.

## Cómo probar desde `/docs`

1. Abre `https://TU-SERVICIO.onrender.com/docs` (si el servicio estuvo inactivo más de 15 minutos, espera cerca de 1 minuto mientras despierta).
2. Despliega `POST /predict` y haz clic en **Try it out**.
3. En el campo `file`, selecciona una foto de una flor (rosa, girasol, tulipán, margarita o diente de león).
4. Haz clic en **Execute** y revisa la respuesta JSON.

## Ejecución local

```bash
pip install -r requirements.txt
uvicorn app:app --reload