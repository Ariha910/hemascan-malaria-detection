import os
import io
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse

app = FastAPI(title="Malaria Detection API")

# Mount the static directory for the frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

# Expose index.html at the root
@app.get("/")
async def read_index():
    return FileResponse("static/index.html")

MODEL_PATH = "outputs/best_model_mac.keras"
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    model = None
    print("Warning: Model not found at", MODEL_PATH)

IMG_SIZE = (96, 96)
CLASSES = ["Parasitized", "Uninfected"]
THRESHOLD = 0.5

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded on the server.")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        image = image.resize(IMG_SIZE)
        
        # Convert to numpy array and scale to float32 [0, 255]
        img_array = np.array(image, dtype=np.float32)
        
        # Expand dims to create a batch of 1
        img_array = np.expand_dims(img_array, axis=0)

        # The model already has rescaling to [0, 1] baked in.
        prediction = model.predict(img_array, verbose=0)[0][0]

        # Get label and confidence
        if prediction >= THRESHOLD:
            label = CLASSES[1]
            confidence = float(prediction)
        else:
            label = CLASSES[0]
            confidence = float(1.0 - prediction)
            
        return JSONResponse({
            "prediction": label,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # 0.0.0.0 exposes the app to your entire local network so other laptops can access it
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
