# 🩺 AI-Assisted Kidney Stone CDSS Dashboard

An advanced, premium-grade Clinical Decision Support System (CDSS) for nephrolithiasis diagnostics. This application combines state-of-the-art Deep Learning models for **classification**, **object detection**, **segmentation**, **explainable AI (Grad-CAM)**, and automated **urology report generation**.

Built with a responsive, glassmorphic medical-dark theme interface, this tool enables clinicians to upload kidney ultrasound scans, analyze them with multiple deep learning backbones, estimate stone sizes, and export formal PDF urology reports.

---

## 🌟 Key Features

### 1. Multi-Backbone Classification
* Supports **ResNet152**, **MobileNetV2**, **EfficientNetB3**, and **DenseNet121** (TensorFlow/Keras) for robust classification.
* Customizable **medical decision thresholds** to optimize sensitivity and minimize critical false negatives.

### 2. Object Detection & Localization
* Integrates **YOLO26m (YOLO11)** and **YOLOv8m** (Ultralytics PyTorch) to locate kidney stones with precision.
* Support for **Ensemble Union** predictions, combining bounding box outputs for high-recall clinical detection.
* Automated bounding box annotation generator utilizing image processing contours as a semi-supervised labelling assistant.

### 3. Structural Segmentation
* Implements an **Attention U-Net** (Oktay et al.) in PyTorch.
* Focuses structural attention on kidney anatomy and filters out acoustic speckle noise inherent in ultrasound scans.

### 4. Explainable AI (XAI)
* Real-time **Grad-CAM (Gradient-weighted Class Activation Mapping)** visualization.
* Dynamic layer traversal allows CAM mapping on any CNN architecture (nested or flat), showing clinicians exactly which pixel features drive the model's diagnostic conclusions.

### 5. Automated Clinical Size Estimation
* Slider-based pixel-to-millimeter calibration representing transducer spacing (defaults to clinical standard `0.15 mm/pixel`).
* Automatically calculates dimensions (length, height) and area of detected kidney stones for staging.

### 6. Clinical PDF Report Generation
* Generates clinical urology reports using **ReportLab**.
* Includes patient demographics, scan metadata, classification metrics, bounding boxes, size estimates, and side-by-side ultrasound/XAI visual attachments.

---

## 📁 Repository Structure

```
Kidney_Stone_Detection/
├── src/                          # Modular pipelines
│   ├── preprocessing.py          # Ultrasound preprocessing & validation
│   ├── classification_efficientnet.py # Classifier architectures (Tensorflow)
│   ├── segmentation_unet.py      # Attention U-Net implementation (PyTorch)
│   ├── yolo26m_detector.py       # YOLO inference, data split & contour annotator
│   ├── explainable_ai.py         # Dynamic Grad-CAM generation
│   ├── size_estimation.py        # Scale calibration & millimeter sizing
│   └── report_generator.py       # Clinical ReportLab PDF compile engine
├── app.py                        # Streamlit multi-stage dashboard
├── train_pipeline.py             # Main pipeline training execution wrapper
├── split_and_train.py            # Train-test-val splitter & trainer
├── train_yolo.py                 # Custom YOLO model trainer script
├── cleanup_training.py           # Temp file & workspace cleaner
├── create_presentation.py        # Automated pptx builder for study presentations
├── Stone detection CNN.ipynb     # Jupyter notebooks for CNN exploration
├── Kidney Stone Final.ipynb      # Notebook for model design experiments
├── requirements.txt              # Project python dependencies
└── .gitignore                    # Prevents checking in heavy weights and datasets
```

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.8 to 3.11 (Python 3.11 recommended)
* CUDA-capable GPU (recommended for training, CPU supported for inference)

### Setup Steps
1. **Clone the Repository**
   ```bash
   git clone https://github.com/abdulhaseeb1308/Kidney_Stone_Detection.git
   cd Kidney_Stone_Detection
   ```

2. **Create and Activate Virtual Environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Model Weights**
   Place your pre-trained weights in the project root:
   * `kidney_stone_resnet152_best.h5` or `kidney_stone_model.h5`
   * `kidney_stone_mobilenetv2_best.h5`
   * `yolo26m.pt`

---

## 🚀 Running the CDSS Dashboard

Launch the Streamlit dashboard by running:
```bash
streamlit run app.py
```
*(If you run `python app.py`, it will automatically bootstrap and launch Streamlit for you)*

Once started, open `http://localhost:8501` in your browser to view the application.

---

## 🔬 Model Details & Training

* **Classification Models**: Built with transfer learning starting from pre-trained ImageNet weights. The classification layers use custom global average pooling, batch normalization, L2 regularization, and dense units optimized using a custom binary focal loss to penalize false negatives.
* **Segmentation**: Attention U-Net employs attention gates in the decoder skip connections to suppress non-kidney background activations.
* **YOLO v8/v11 Object Detection**: Finetuned using transfer learning on annotated kidney ultrasound images. Bounding boxes represent the localized stone position, validated against clinician ground-truth contours.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
