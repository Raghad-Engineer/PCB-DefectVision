# PCB-DefectVision: Automated Optical Inspection (AOI) Classifier

## Overview
**PCB-DefectVision** is a lightweight Computer Vision & Machine Learning system designed for hardware manufacturing quality control. It inspects Printed Circuit Board (PCB) trace images to automatically detect and classify manufacturing defects:
- **Normal PCB:** Intact parallel copper traces and solder pads.
- **Open Circuit:** Broken or missing copper trace segments.
- **Solder Bridge:** Unintended metallic short-circuits bridging adjacent traces.

## How It Works
1. **Procedural PCB Image Synthesis:** Generates grayscale PCB trace layouts with realistic sensor noise and controlled defect injection.
2. **Computer Vision Feature Extraction (`OpenCV`):**
   - Applies Gaussian smoothing, binary thresholding, and Canny edge detection.
   - Measures connected component topology (detecting splits caused by open circuits).
   - Uses horizontal morphological opening to isolate vertical solder bridges.
   - Extracts scale- and translation-invariant **Hu Moments**.
3. **Classification (`SVM`):** Trains a Radial Basis Function Support Vector Machine (`SVC`) that runs rapidly on standard CPUs without requiring a GPU.

## Dataset Transparency Note
> **Important:** All PCB images in this repository are **synthetically generated** using `OpenCV` drawing primitives and Gaussian noise in `main.py`. No external industrial dataset is required to run the pipeline.

## Libraries & Algorithms
- **Algorithms:** Morphological Image Processing, Connected Component Analysis, Hu Moments, Support Vector Machine (`SVC`)
- **Libraries:** `opencv-python`, `numpy`, `scikit-learn`, `matplotlib`

## Setup & Running on Windows (VS Code)
1. Open the `PCB-DefectVision` folder in **Visual Studio Code**.
2. Create and activate a virtual environment in the terminal:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the script:
   ```bash
   python main.py
   ```

## Future Improvements
- Extend the image generator to support 45-degree diagonal routing and via holes.
- Add bounding-box localization (`cv2.findContours`) to highlight exact defect coordinates on the board.
