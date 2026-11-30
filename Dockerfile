# CIFAR-10 classifier: TensorFlow Serving (model) + Flask (web app) in one container.
#
# Build and run locally (needs Docker):
#   docker build -t cifar10-app .
#   docker run -p 7860:7860 cifar10-app
# then open http://localhost:7860
#
# The official TensorFlow Serving image (Ubuntu 22.04) already contains tensorflow_model_server;
# same version as the TensorFlow used to train and export the model.
FROM tensorflow/serving:2.21.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip unzip curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip3 install --no-cache-dir -r app/requirements.txt

COPY app/ app/
COPY test_images/ test_images/

# SavedModel for TF Serving: /models/cifar10/1/saved_model.pb
RUN mkdir -p /models \
    && unzip -q app/cifar10_savedmodel.zip -d /models \
    && rm app/cifar10_savedmodel.zip

ENV TF_SERVING_URL=http://127.0.0.1:8501 \
    PORT=7860
EXPOSE 7860

# Replace the image's default entrypoint (TF Serving only) with our script (TF Serving + Flask)
ENTRYPOINT []
CMD ["bash", "app/start.sh"]
