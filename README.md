# 🫁 Binary Red Panda Optimization for Feature Selection in Chest X-ray Classification

<p align="center">

**An AI-Driven Medical Image Classification and Optimization Framework**

Using Fine-tuned EfficientNetB0 and Binary Red Panda Optimization (bRPO)

</p>

---

## 📌 Overview

This project presents a deep learning-based framework for automated chest X-ray classification using **fine-tuned EfficientNetB0** combined with **Binary Red Panda Optimization (bRPO)** for intelligent feature selection.

The framework aims to classify chest X-ray images into three categories:

- **Normal**
- **Non-COVID Infection**
- **COVID-19**

The proposed approach extracts deep features from chest X-ray images using EfficientNetB0 and applies a bio-inspired optimization algorithm to identify a compact subset of informative features.

The selected features are subsequently evaluated using machine learning classifiers, with comparisons against other binary metaheuristic optimization algorithms.

## 🎯 Objectives

- Develop a deep learning framework for multi-class chest X-ray classification.
- Fine-tune pretrained EfficientNetB0 for medical image feature extraction.
- Implement Binary Red Panda Optimization for feature selection.
- Reduce redundant and less informative deep features.
- Compare bRPO against bPSO, bGWO and bWOA.
- Evaluate classification performance using multiple machine learning classifiers.
- Analyze model behavior using Grad-CAM visualizations.

## 🏗️ Proposed Methodology

The framework consists of the following stages:

**1. Dataset Preparation**

- Utilize the COVID-QU-Ex chest X-ray dataset.
- Resize images to 224 × 224 pixels.
- Apply image preprocessing and training-only augmentation.
- Use predefined training, validation and testing splits.

**2. Deep Feature Extraction**

- Utilize ImageNet-pretrained EfficientNetB0.
- Fine-tune the network using transfer learning.
- Extract 1,280-dimensional feature vectors using global average pooling.
- Standardize features using training data statistics.

**3. Optimization-Based Feature Selection**

Apply Binary Red Panda Optimization to identify informative features.

The selected features are compared against:

- Binary Red Panda Optimization (bRPO)
- Binary Particle Swarm Optimization (bPSO)
- Binary Grey Wolf Optimization (bGWO)
- Binary Whale Optimization Algorithm (bWOA)

**4. Classification**

Evaluate selected feature subsets using:

- Support Vector Machine (SVM)
- Linear Discriminant Analysis (LDA)
- Decision Tree (DT)

**5. Performance Evaluation**

Assess model performance using:

- Accuracy
- Sensitivity
- Specificity
- ROC-AUC
- Confusion Matrix
- DeLong Statistical Test

**6. Model Explainability**

Use Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize regions influencing the CNN's predictions.

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| CNN Architecture | EfficientNetB0 |
| Optimization | bRPO, bPSO, bGWO, bWOA |
| Machine Learning | Scikit-learn |
| Numerical Computing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Image Processing | OpenCV |
| Development Environment | Google Colab |
| Hardware | NVIDIA Tesla T4 GPU |

## 📊 Dataset Information

**Primary Dataset: COVID-QU-Ex**

The primary dataset contains 33,920 chest X-ray images distributed across three categories.

| Dataset Split | COVID-19 | Non-COVID | Normal | Total |
|---|---:|---:|---:|---:|
| Training | 7,658 | 7,208 | 6,849 | 21,715 |
| Validation | 1,903 | 1,802 | 1,712 | 5,417 |
| Testing | 2,395 | 2,253 | 2,140 | 6,788 |

**External Evaluation Dataset: Kermany Pediatric Chest X-ray Dataset**

- Total images: 5,856
- Normal: 1,583
- Pneumonia: 4,273

The external evaluation uses a binary Normal-versus-Infection classification task.

*Note: Dataset files are not included in this repository. Please obtain them from their original sources and follow the applicable licensing conditions.*

## 📈 Experimental Results

### Comparative Performance – SVM Classifier

| Model | Accuracy | AUC |
|---|---:|---:|
| EfficientNetB0 (No Feature Selection) | 92.62% | 0.9847 |
| EfficientNetB0 + bRPO | 93.22% | 0.9891 |
| EfficientNetB0 + bPSO | 93.35% | 0.9890 |
| EfficientNetB0 + bGWO | 93.47% | 0.9893 |
| EfficientNetB0 + bWOA | 93.14% | 0.9890 |

### Feature Selection Results

| Optimization Algorithm | Selected Features |
|---|---:|
| No Feature Selection | 1,280 |
| bRPO | 644.5 ± 31.8 |
| bPSO | 627.5 ± 21.9 |
| bGWO | 639.0 ± 25.5 |
| bWOA | 538.5 ± 40.3 |

### Key Findings

- bRPO reduced the original 1,280-dimensional feature representation to approximately 645 features.
- bRPO + SVM achieved an average test accuracy of 93.22%.
- bGWO achieved the highest average test accuracy of 93.47% among the compared SVM approaches.
- Feature selection improved SVM performance over the no-selection baseline.
- External evaluation demonstrated the challenges of generalization across datasets.

## 🔍 Model Explainability – Grad-CAM

Grad-CAM visualizations were generated to examine the regions influencing EfficientNetB0 predictions.

The analysis revealed that some highlighted regions extended beyond the lungs, indicating potential shortcut-learning behavior.

These findings emphasize the importance of model interpretability and careful validation in medical image classification.

## 📂 Repository Structure

```text
binary-red-panda-cxr-classification/
│
├── README.md
│
├── notebooks/
│   └── chest_xray_classification.ipynb
│
├── paper/
│   └── research-paper.pdf
│
├── src/
│   └── [Python source files]
│
├── results/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── convergence.png
│   └── gradcam/
│
├── requirements.txt
│
└── .gitignore
```

## ⚙️ Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/binary-red-panda-cxr-classification.git
```

**2. Navigate to the project directory**

```bash
cd binary-red-panda-cxr-classification
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the notebook**

Open the Jupyter notebook:

```bash
jupyter notebook
```

Alternatively, upload the notebook to Google Colab and configure the dataset paths before execution.

*Note: Execution requires the datasets and any necessary configuration. The complete standalone Python source-code package should be added as it is extracted and organized from the research notebook.*


## 🚀 Future Enhancements

- Evaluate multi-backbone feature fusion using DenseNet121, ResNet50 and EfficientNetB0.
- Investigate more random seeds for robust statistical comparisons.
- Incorporate lung segmentation and image-marker masking.
- Explore domain adaptation and model calibration.
- Improve external dataset generalization.
- Investigate hybrid optimization algorithms.

## 👩‍💻 Authors

**Ankitha Machagari**  
**Akankasha Priyadarsini**  
**Dr. Bibhuprasad Sahu**

Symbiosis Institute of Technology, Hyderabad Campus  
Symbiosis International University, Pune, India.

## 📄 Research Paper

The complete research paper is available in the `paper/` directory.

**Title:** Binary Red Panda Optimization for Feature Selection on Fine-tuned EfficientNetB0 Features in Chest X-ray Classification.

## ⚖️ Disclaimer

This project is developed for academic research and educational purposes only. It is an experimental research prototype and is not intended to replace professional medical diagnosis or clinical decision-making.

## ⭐ Acknowledgements

We acknowledge the dataset contributors, open-source deep learning frameworks, and researchers whose work contributed to this study.
