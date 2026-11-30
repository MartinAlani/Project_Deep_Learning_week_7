# Project notes for Claude

## Working conventions
- **Conversation with the user: Spanish.** The user is new to deep learning: go step by step,
  explain the *what* and *why* of each cell, and wait for them to run things in Colab.
- **All project work in English:** code, comments, docstrings, notebook text, README, report,
  commit messages.
- **Git authorship:** commits must show only the user as author. Before committing, set
  `user.name` / `user.email` to match the author of the `Initial commit` (74d1b90). Do NOT add
  `Co-Authored-By` or `Claude-Session` trailers to commit messages.
- Commit directly to `main` (user-approved workflow) and push so the user can open notebooks in Colab.
- The repo stays **public** (user decision, so Colab badges work without extra authorization).
  Claude cannot change repo settings through the proxy; the user does it in GitHub Settings.
- One notebook per phase in `notebooks/`, each with an "Open in Colab" badge; add each new
  notebook to the table in `README.md`.
- Notebooks run in **Google Colab (T4 GPU)**, TensorFlow 2.21. The CIFAR-10 download host is
  blocked in the Claude container, so test notebooks there with fake CIFAR-shaped data
  (monkeypatch `keras.datasets.cifar10.load_data`) before pushing.
- Each notebook must be self-contained (reload data with the same `SEED = 42` split:
  45k train / 5k val / 10k test, stratified) because Colab sessions don't share state.

## Decisions taken
- Trained models + history JSON are saved to Google Drive: `MyDrive/project_deep_learning_week_7/models/` (later notebooks load from there).
- Dataset: CIFAR-10. Framework: TensorFlow/Keras (TF Serving bonus planned for deployment).
- Normalization via `Rescaling(1/255)` **inside the model** (raw uint8 images in deployment).
- Augmentation: RandomFlip("horizontal"), RandomTranslation(0.1, 0.1), RandomZoom(0.1).
- Transfer learning: Resizing + model-specific scaling live inside the model (app sends raw 32x32 uint8). ResNet50V2 chosen over ResNet50 (simple [-1,1] scaling, no Lambda layer). VGG16 discarded (138M params, slow, big file).
- `tf.data` pipeline, batch size 64, labels as integers (use sparse categorical cross-entropy).

## Progress
- [x] Phase 0 — Project structure, requirements.txt, README
- [x] Phase 1 — `01_data_preprocessing.ipynb` (user ran it in Colab successfully, up to the augmentation cells)
- [x] Phase 2 — `02_custom_cnn.ipynb` run in Colab: val_acc 0.8648, val_loss 0.4134, best epoch 44/54 (early stop), 14.0 min on T4, 552k params. Saved to Drive: custom_cnn.keras, custom_cnn_history.json, custom_cnn_learning_curves.png
- [x] Phase 3 — `03_evaluation.ipynb` run: test acc 0.8511 (val 0.8648), test macro P/R/F1 0.8531/0.8511/0.8507. Best F1: automobile .944, ship .928, truck .922; worst: cat .706, dog .780, bird .788. Top confusion dog<->cat (129+114). Insights: vehicles > animals, frog = fallback (high recall, low precision), background bias (ship/bird->airplane), label noise, overconfidence. Saved to Drive `results/`
- [x] Phase 4 — `04_transfer_learning.ipynb` run. Stage 1 val acc: EfficientNetB0 0.8862 (10 ep), MobileNetV2 0.8370 (7 ep), ResNet50V2 0.8282 (7 ep). Fine-tuned EfficientNetB0: val ~0.955 (15 ep, no early stop), TEST acc 0.9551, macro P/R/F1 0.9551/0.9551/0.9549, 1.92 ms/image. Biggest F1 gains: cat +.19, bird +.176, dog +.136. Best model = EfficientNetB0 fine-tuned → `models/tl_efficientnet_b0_finetuned.keras` (deploy this). Section 9: CNN 6.76 MB / 14.0 min / 0.187 ms; EffNet 80.93 MB (incl. optimizer state, weights ~16 MB) / 32.1 min / 1.92 ms. Stage 1 minutes: EffNet 6.3, MobileNet 3.5, ResNet 4.5 (fine-tune ~25.8). Phase 5: export model WITHOUT optimizer
- [x] Phase 5 — deployment DONE: live at https://cifar10-classifier-2ajj.onrender.com served by TF Serving (user confirmed 10/10 samples, commit 5fe15d8). Plan: (1) `05_export_model.ipynb` → rebuild float32 inference model w/o augmentation, copy weights, check test acc, keras `model.export()` (35 MB). NOT `tf.saved_model.save`: smaller (19.8 MB) but TF Serving fails on every predict with 'Could not find variable ...' (each Keras 3 variable is saved twice, TF1-session restore fills only one copy). Root cause found on Render; reproduced locally with `tf.compat.v1.saved_model.loader.load` (= how TF Serving loads). Claude re-exported the user's uploaded weights with model.export() (identical probabilities, 10/10 with TF1-session loading) and committed the new 30.3 MB zip via git (GitHub web limit is 25 MB). nb05 now uses model.export() + TF1-session check; output key is `output_0` (REST response is still `predictions`) to Drive `export/serving/cifar10/1/` with signature input `image` [None,32,32,3] float32 → output `output_0`; zips `cifar10_savedmodel.zip` (~15 MB, <25 MB GitHub web limit) + `test_images.zip` (10 CIFAR test PNGs, one per class) and downloads them. Written & tested. First user run failed the accuracy check (0.8023 vs 0.9551): base was rebuilt with weights=None, but Keras adds an extra input Rescaling layer to EfficientNet when weights="imagenet" (238 vs 237 layers). Fixed (weights="imagenet" + layer-count assert); verified identical probabilities vs a stand-in built like nb04. User re-ran it: inference acc 0.9548 vs 0.9551 (fp16→fp32 rounding, 3 images), SavedModel 19.8 MB, zip 15.4 MB. User uploaded `app/cifar10_savedmodel.zip` + 10 PNGs in `test_images/` (verified 10/10 correct with the real SavedModel). (2) DONE: Flask app in `app/` calling TF Serving REST (localhost:8501/v1/models/cifar10:predict). (3) DONE: `Dockerfile` (FROM tensorflow/serving:2.21.0, Ubuntu 22.04, py3.10) + `app/start.sh` (TF Serving bg → wait AVAILABLE → gunicorn :7860). Tested here: local backend + TF Serving REST client vs a mock server + gunicorn; NOT tested: docker build (no daemon) and real TF Serving. (4) Hugging Face Docker Spaces are now PAID (only Static is free) → switched to Render free web service (Docker from the public GitHub repo, 512 MB RAM, 0.1 CPU, sleeps after 15 min idle). `deploy/huggingface/` removed. Render deploys from a *public repo URL* do NOT auto-deploy: user must click Manual Deploy → Deploy latest commit after each push. App URL: https://cifar10-classifier-2ajj.onrender.com. Debugging a TF Serving HTTP 400 on every predict (even 1 black image in warm-up); signature is correct (image [-1,32,32,3] float → predictions [-1,10]), graph ops are ordinary, no GPU device pinning. Log showed 'Local rendezvous is aborting with status: ABORTED'. Thread flags removed (not the cause). Error detail now shown on the page. (5) test_images/.
  Note: in the Claude container the auto-mode classifier blocks installing/running TF Serving (apt key / extracted binary), so TF Serving can only be verified on the deployed Space unless the user allows it.
- [~] Phase 6 — DONE: `report/report.pdf` (11 pages, from `report/report.html` via Playwright print), `report/presentation.pptx` (9 slides, English speaker notes; built with pptxgenjs from a scratch script, not in repo), figures in `report/figures/` (user uploaded 7 from Drive; `report/make_figures.py` makes the rest). Presentation format: 4 min slides + 3 min demo. Remaining: user review, optional Spanish notes, delete CLAUDE.md before submission ← **current**
- [~] `report/presentation_notes.txt` — slide-by-slide speaker notes + Q&A, covers Phases 0-5 (slides 1-27); extend after each phase
- [ ] Before submission: delete this `CLAUDE.md` file (user request)
