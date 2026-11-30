# Image Classification with CNNs — CIFAR-10

Deep Learning project (Ironhack, week 7): build a Convolutional Neural Network to classify the
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset, compare it with transfer learning
on pre-trained models, and deploy the best model as a Flask web app.

- **Dataset:** CIFAR-10 — 60,000 colour images (32×32) in 10 classes
- **Framework:** TensorFlow / Keras
- **Training environment:** Google Colab (GPU)

## Results

| Model (test set, 10,000 images) | Accuracy | Macro F1 | Parameters |
|---|---|---|---|
| Custom CNN (VGG-style, trained from scratch) | 85.1% | 0.851 | 0.55 M |
| **EfficientNetB0, ImageNet weights, fine-tuned** | **95.5%** | **0.955** | 4.06 M |

Transfer learning makes 3.3× fewer errors, with the biggest gains on the hardest classes
(cat +19, bird +18, dog +14 F1 points). Full analysis in the [report](report/report.pdf).

## Notebooks

| # | Notebook | Content | Open |
|---|----------|---------|------|
| 1 | [`01_data_preprocessing.ipynb`](notebooks/01_data_preprocessing.ipynb) | Data loading, exploration, train/val/test split, normalization, augmentation, `tf.data` pipeline | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/01_data_preprocessing.ipynb) |
| 2 | [`02_custom_cnn.ipynb`](notebooks/02_custom_cnn.ipynb) | Custom VGG-style CNN, training with Adam + early stopping, learning curves | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/02_custom_cnn.ipynb) |
| 3 | [`03_evaluation.ipynb`](notebooks/03_evaluation.ipynb) | Test-set evaluation: accuracy, precision, recall, F1, confusion matrix, error analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/03_evaluation.ipynb) |
| 4 | [`04_transfer_learning.ipynb`](notebooks/04_transfer_learning.ipynb) | MobileNetV2 vs ResNet50V2 vs EfficientNetB0 (feature extraction), fine-tuning of the best, comparison with the custom CNN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/04_transfer_learning.ipynb) |
| 5 | [`05_export_model.ipynb`](notebooks/05_export_model.ipynb) | Export the best model (float32, no augmentation, no optimizer) as a SavedModel for TensorFlow Serving + sample test images | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/05_export_model.ipynb) |

## Web app (deployment)

**Live demo:** https://cifar10-classifier-2ajj.onrender.com (free plan: after 15 minutes without visits it sleeps, and the first request takes about a minute to wake it up).

The best model (EfficientNetB0 fine-tuned, 95.5% test accuracy) is deployed as a Flask web app:
users upload one or more images and get the predicted class with the probability of each class.

```
Browser ──upload──▶ Flask (app/app.py) ──REST──▶ TensorFlow Serving ──▶ SavedModel (models/cifar10/1)
        ◀─results──                    ◀─10 probabilities per image──
```

- `app/model_client.py`: image preprocessing (EXIF rotation, RGB, center crop, resize to 32×32) and
  the TensorFlow Serving REST client. Without TF Serving it falls back to loading the SavedModel locally.
- `app/app.py`: routes `/` (upload page), `/predict`, `/samples` (the 10 images in `test_images/`),
  `/api/predict` (JSON) and `/health`.
- `Dockerfile` + `app/start.sh`: one container running TensorFlow Serving 2.21 and the Flask app (gunicorn).
- Hosted on Render (free plan), which builds the `Dockerfile` straight from this repository.

Run locally without Docker (uses TensorFlow directly instead of TF Serving):

```bash
pip install -r app/requirements.txt tensorflow
unzip app/cifar10_savedmodel.zip -d app/models
python app/app.py
```

Run locally with Docker (TensorFlow Serving + Flask), then open http://localhost:7860:

```bash
docker build -t cifar10-app .
docker run -p 7860:7860 cifar10-app
```

## Report and presentation

- [`report/report.pdf`](report/report.pdf): full project report (approach, architectures, preprocessing, training details, results, best model, insights, deployment)
- [`report/presentation.pptx`](report/presentation.pptx): 9-slide presentation (4 minutes + live demo), with speaker notes; opens in PowerPoint and Google Slides
- [`report/qa_preparation.txt`](report/qa_preparation.txt): extended notes and likely questions for the oral assessment
- [`report/figures/`](report/figures/): all figures; `report/make_figures.py` regenerates the diagrams and the F1 comparison chart

## Project structure

```
├── notebooks/      # Jupyter notebooks, one per project phase
├── models/         # Trained models (not tracked by git)
├── app/            # Flask web app + exported SavedModel (cifar10_savedmodel.zip)
├── report/         # PDF report, presentation and figures
├── test_images/    # 10 sample test images (one per class) to try the app
├── Dockerfile      # TensorFlow Serving + Flask container
└── requirements.txt
```

## Setup

The notebooks are designed for Google Colab: click an **Open in Colab** badge above and select
*Runtime → Change runtime type → T4 GPU*.

To run locally instead:

```bash
pip install -r requirements.txt
```
