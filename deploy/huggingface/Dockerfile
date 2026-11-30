# Dockerfile for the Hugging Face Space.
# It downloads the code and the model from the GitHub repository at build time,
# so the Space itself only needs this file and README.md.
# To deploy a new version of the code: Space → Settings → "Factory rebuild".
FROM tensorflow/serving:2.21.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip unzip curl git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/MartinAlani/project_deep_learning_week_7.git /srv
WORKDIR /srv

RUN pip3 install --no-cache-dir -r app/requirements.txt \
    && mkdir -p /models \
    && unzip -q app/cifar10_savedmodel.zip -d /models \
    && rm app/cifar10_savedmodel.zip

ENV TF_SERVING_URL=http://127.0.0.1:8501 \
    PORT=7860
EXPOSE 7860

ENTRYPOINT []
CMD ["bash", "app/start.sh"]
