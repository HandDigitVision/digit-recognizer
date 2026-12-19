# DigitSense AI — Handwritten Digit Recognition

DigitSense AI is a local web application for running and comparing four trained handwritten-digit classifiers. It combines a FastAPI inference service with a responsive, dependency-light HTML/CSS/JavaScript interface.

## Features

- Draw a digit with a mouse or touch input, or upload a PNG/JPG image.
- Run inference with all available models or choose one model.
- Compare predicted digits, confidence, per-class probabilities, and measured inference time.
- Review reported evaluation metrics, per-class classification reports, and confusion matrices.
- Switch ResNet-18, MobileNetV2, and LeNet-5 confusion matrices between overall, N-MNIST, and SVHN test domains where those files are available.
- Use the interface on desktop, tablet, and mobile layouts.

## Models and inference

The application uses locally implemented architectures and the trained checkpoints included in this repository:

| Model | Checkpoint |
| --- | --- |
| ResNet-18 | `resnet18_best_model.pth` |
| CBAM-DenseNet-56 | `drive-download-20261219T031130Z-1-001/best_model.pth` |
| MobileNetV2 | `results/checkpoints/best_model.pth` |
| LeNet-5 | `results_B/best_model.pth` |

Uploaded or drawn images are converted to RGB, resized to 32×32, converted to tensors, and normalized with mean `[0.5, 0.5, 0.5]` and standard deviation `[0.5, 0.5, 0.5]`. Inference uses CUDA when available and otherwise uses CPU.

Evaluation metrics and classification reports are read from the supplied result files. Missing values are shown as unavailable rather than inferred. The workspace includes ResNet-18 confusion-matrix images but does not include a ResNet-18 metrics or classification-report file, so those metric fields remain blank.

## Run locally (Windows PowerShell)

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). FastAPI's interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API

- `GET /api/models` — model availability, reported metrics, and confusion-matrix URLs.
- `POST /api/predict` — multipart form fields `image` (PNG/JPG) and `model` (`all`, `resnet18`, `densenet56`, `mobilenetv2`, or `lenet5`).
- `GET /api/confusion/{model_id}?domain={all|nmnist|svhn}` — the available confusion-matrix image for a model and test domain.

## Project layout

```text
app/                         FastAPI routes and model definitions
static/                      Demo, evaluation, and responsive UI
tests/                       Focused inference and metadata tests
drive-download-...-1-001/    CBAM-DenseNet-56 checkpoint and reports
results/                     MobileNetV2 checkpoint and evaluation files
results_B/                   LeNet-5 checkpoint and evaluation files
resnet18_*.png               ResNet-18 confusion matrices by test domain
resnet18_best_model.pth      ResNet-18 checkpoint
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_inference
```
