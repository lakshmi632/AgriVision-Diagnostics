# AgriVision Diagnostics

**Automated Foliar Disease Screening for Tomato and Potato Crops with Grad-CAM Visual Attribution**

AgriVision Diagnostics is an end-to-end computer vision web application built with **TensorFlow/Keras** and **Streamlit**. Using transfer learning with **MobileNetV2**, it classifies foliar diseases in **Tomato** (*Solanum lycopersicum*) and **Potato** (*Solanum tuberosum*) leaves, highlights the exact lesion regions driving each prediction via **Grad-CAM heatmaps**, and filters out non-leaf or low-confidence inputs before generating diagnostic guidance.

---

## Key Features

- **Transfer Learning Backbone:** Fine-tuned MobileNetV2 trained on Tomato and Potato subsets of the PlantVillage dataset.
- **Grad-CAM Visual Attribution:** Overlays model attention maps onto each leaf specimen to verify that predictions focus on actual lesions rather than background artifacts.
- **Non-Leaf & Confidence Guardrails:**
  - Pre-screens uploads in HSV color space to reject screenshots, documents, and non-foliage images.
  - Flags predictions below an **80% confidence threshold** as *Inconclusive Screening* to prevent false disease alerts.
- **Batch Processing & Camera Support:** Supports multi-file drag-and-drop uploads as well as live camera capture.
- **Actionable Agronomy Guidance & CSV Export:** Displays crop-specific management advice, Kisan Call Centre helpline info (`1800-180-1551`), summary metrics, and one-click CSV report export.

---

## Application Preview

### 1. Dashboard & Batch Screening Interface
![AgriVision Diagnostics Dashboard](assets/s1.png)

### 2. Disease Detection & Grad-CAM Attribution
![Grad-CAM Disease Detection](assets/s2.png)

### 3. Non-Leaf Input Rejection Guardrail
![Non-Leaf Validation Error](assets/s3.png)

### 4. Low-Confidence / Inconclusive Screening Guardrail
![Inconclusive Screening Threshold](assets/s4.png)

---

## Project Structure

```text
├── assets/              # UI screenshots (s1.png, s2.png, s3.png, s4.png)
├── app.py               # Streamlit web application (AgriVision Diagnostics UI & Grad-CAM)
├── train.py             # Model training pipeline (baseline & MobileNetV2 transfer learning)
├── evaluate.py          # Model evaluation script (macro F1, metrics on test/field data)
├── model.keras          # Trained Keras model artifact (generated after training)
├── classes.json         # Class index-to-label mapping (generated after training)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## Setup & Local Installation

### 1. Clone the repository
```bash
git clone [https://github.com/lakshmi632/](https://github.com/lakshmi632/)<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
*(Core packages required: `tensorflow`, `streamlit`, `numpy`, `pandas`, `pillow`)*

### 4. Run the web application
Ensure `model.keras` and `classes.json` are placed in the root project directory alongside `app.py`, then launch Streamlit:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

> **Compatibility Tip:** If `model.keras` fails to load due to a Keras/TensorFlow version mismatch, check the version used during training (`print(tf.__version__)` in Google Colab) and install the matching version locally.

---

## Training in Google Colab

Training on a cloud GPU is recommended to avoid local RAM constraints:

1. Open [Google Colab](https://colab.research.google.com/) and switch the runtime to GPU (**Runtime → Change runtime type → T4 GPU**).
2. Upload `train.py` (and `evaluate.py`) via the left **Files** panel.
3. Clone the dataset and run training:
   ```python
   !git clone --depth 1 [https://github.com/spMohanty/PlantVillage-Dataset.git](https://github.com/spMohanty/PlantVillage-Dataset.git)
   !python train.py
   ```
4. Download the generated `model.keras` and `classes.json` files and place them in your local project folder.

---

## Experiments & Evaluation

Compare model generalization across three evaluation setups using **Macro F1-Score**:

1. **Baseline Model:**
   ```bash
   python train.py --baseline
   ```
2. **MobileNetV2 Transfer Learning:**
   ```bash
   python train.py
   ```
3. **Real-World Field Evaluation:**
   Organize field-captured photos into class subfolders under `field_photos/<class_name>/` and run:
   ```bash
   python evaluate.py
   ```

### Results

| Experiment | Dataset Split | Macro F1-Score | Notes |
| :--- | :--- | :---: | :--- |
| Baseline CNN | PlantVillage Validation | *TBD* | Train from scratch |
| MobileNetV2 Transfer Learning | PlantVillage Validation | *TBD* | Pretrained ImageNet weights |
| MobileNetV2 Transfer Learning | `field_photos/` (Real-world) | *TBD* | Uncontrolled lighting & backgrounds |

---

## Known Limitations & Disclaimer

- **Domain Shift:** PlantVillage training images feature single leaves photographed against uniform studio backgrounds; real-world field images with complex foliage backgrounds or harsh shadows may yield lower confidence scores.
- **Dataset Split Leakage:** Near-duplicate images of the same leaf in PlantVillage can inflate random split validation accuracy compared to field performance.
- **Out-of-Scope Crops:** While the HSV color filter rejects non-leaf images, leaves from crops other than Tomato or Potato may still be mapped to the closest known class or flagged as inconclusive.
- **Advisory Notice:** This tool is intended strictly as an early screening aid—consult a local agricultural extension officer before applying chemical treatments.


## Group Members

**1. Lakshmi Priya P V**

**2. Shreya Sudheer U**

**3. Malavika P Raju**


Computer Science and Engineering

APJ Abdul Kalam Technological University (KTU)

MES College of Engineering

**Areas of Interest:**

- Artificial Intelligence
- Machine Learning
- Data Science
- Python Development
- Natural Language Processing

**Connect With Me**

- LinkedIn: https://www.linkedin.com/in/lakshmi-priya-p-v-a37423360/
- GitHub: https://github.com/lakshmi632

---
