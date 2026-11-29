# Image Classification with CNNs — CIFAR-10

Deep Learning project (Ironhack, week 7): build a Convolutional Neural Network to classify the
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset, compare it with transfer learning
on pre-trained models, and deploy the best model as a Flask web app.

- **Dataset:** CIFAR-10 — 60,000 colour images (32×32) in 10 classes
- **Framework:** TensorFlow / Keras
- **Training environment:** Google Colab (GPU)

## Notebooks

| # | Notebook | Content | Open |
|---|----------|---------|------|
| 1 | [`01_data_preprocessing.ipynb`](notebooks/01_data_preprocessing.ipynb) | Data loading, exploration, train/val/test split, normalization, augmentation, `tf.data` pipeline | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/01_data_preprocessing.ipynb) |
| 2 | [`02_custom_cnn.ipynb`](notebooks/02_custom_cnn.ipynb) | Custom VGG-style CNN, training with Adam + early stopping, learning curves | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/02_custom_cnn.ipynb) |
| 3 | [`03_evaluation.ipynb`](notebooks/03_evaluation.ipynb) | Test-set evaluation: accuracy, precision, recall, F1, confusion matrix, error analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/03_evaluation.ipynb) |
| 4 | [`04_transfer_learning.ipynb`](notebooks/04_transfer_learning.ipynb) | MobileNetV2 vs ResNet50V2 vs EfficientNetB0 (feature extraction), fine-tuning of the best, comparison with the custom CNN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/04_transfer_learning.ipynb) |
| 5 | [`05_export_model.ipynb`](notebooks/05_export_model.ipynb) | Export the best model (float32, no augmentation, no optimizer) as a SavedModel for TensorFlow Serving + sample test images | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MartinAlani/project_deep_learning_week_7/blob/main/notebooks/05_export_model.ipynb) |

## Project structure

```
├── notebooks/      # Jupyter notebooks, one per project phase
├── models/         # Trained models (not tracked by git)
├── app/            # Flask deployment app
├── report/         # PDF report and presentation
├── test_images/    # Sample images to test the deployed app
└── requirements.txt
```

## Setup

The notebooks are designed for Google Colab: click an **Open in Colab** badge above and select
*Runtime → Change runtime type → T4 GPU*.

To run locally instead:

```bash
pip install -r requirements.txt
```
