# 🦠 HemaScan — Malaria Cell Detection

A deep learning web application that detects **malaria-infected blood cells** from microscopy images using a fine-tuned **EfficientNetB0** model served via a **FastAPI** backend and a polished frontend UI.

---

## 🚀 Features

- 🔬 Upload a cell image and get instant **Parasitized / Uninfected** prediction
- 📊 Confidence score displayed with every result
- ⚡ Powered by EfficientNetB0 (transfer learning, two-stage fine-tuning)
- 🌐 FastAPI REST backend with auto-generated Swagger docs
- 🎨 Responsive, modern frontend (HTML/CSS/JS)

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Model | TensorFlow / Keras — EfficientNetB0 |
| Backend | FastAPI + Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Image Processing | Pillow, NumPy |

---

## 📁 Project Structure

```
FinalAISubmission/
├── app.py               # FastAPI server
├── train_malaria.py     # Model training pipeline
├── requirements.txt     # Python dependencies
├── static/
│   ├── index.html       # Frontend UI
│   ├── style.css        # Styles
│   └── script.js        # Frontend logic
└── outputs/             # Trained model saved here (not tracked by git)
```

---

## ⚙️ Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Install dependencies
```bash
pip3 install -r requirements.txt
```

### 3. Train the model (optional — skip if you have a pre-trained `.keras` file)
```bash
python3 train_malaria.py
```
> Place the [Cell Images Dataset](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) inside `dataset/cell_images/`.

### 4. Start the server
```bash
python3 app.py
```

### 5. Open the app
Visit **[http://localhost:8000](http://localhost:8000)** in your browser.

---

## 🔗 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the frontend |
| `POST` | `/predict` | Upload an image, returns prediction |
| `GET` | `/docs` | Swagger UI (interactive API docs) |

---

## 📊 Model Performance

- Architecture: EfficientNetB0 with custom classification head
- Training: Two-stage fine-tuning (frozen base → partial unfreeze)
- Input size: 96×96 RGB
- Threshold: 0.5 (sigmoid output)

---

## 📄 License

MIT License
