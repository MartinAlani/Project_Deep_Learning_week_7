---
title: CIFAR-10 Image Classifier
emoji: 🖼️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: EfficientNetB0 fine-tuned on CIFAR-10, served with TF Serving
---

# CIFAR-10 image classifier

Upload one or more images and get the predicted CIFAR-10 class with the probability of each of
the 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

- **Model:** EfficientNetB0 pre-trained on ImageNet and fine-tuned on CIFAR-10 (95.5% test accuracy)
- **Serving:** TensorFlow Serving 2.21 (REST API) + Flask web app, in one Docker container
- **Source code, notebooks and report:** https://github.com/MartinAlani/project_deep_learning_week_7
