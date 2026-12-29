# Explainable Multi-View Deep Learning for ACL Tear Detection

A research project exploring deep learning approaches for knee MRI analysis, with an emphasis on anterior cruciate ligament (ACL) tear detection using multi-view MRI data.

The repository includes experiments with neural-network baselines, convolutional architectures, squeeze-and-excitation (SE) variants, Vision Transformers, transfer-learning models, federated-learning workflows, and fuzzy-logic-based processing. It also includes video demonstrations of explainability visualizations.

## Repository Contents

| File | Description |
|---|---|
| `final_acl.ipynb` | Main experimental notebook containing model implementations and experiments for MRI-based classification. |
| `XAI.mp4` | Explainability visualization video. |
| `XAI_gradcam_sagittal.mp4` | Grad-CAM explainability visualization for the sagittal MRI view. |

## Research Scope

The notebook is organized into several experimental sections:

### 1. Neural-network baseline
- Fully connected neural-network (FNN) experiments.
- Comparisons with and without data augmentation.

### 2. Convolutional neural networks
- CNN-based classification.
- CNN models with squeeze-and-excitation (SE) attention.
- Experiments with and without augmentation.

### 3. Vision Transformer
- ViT-based classification experiments.
- Experiments with and without augmentation.

### 4. Transfer learning
The notebook includes experiments with:
- ResNet
- ResNet34 with SE
- VGG16
- VGG16 with SE
- VGG19
- VGG19 with SE

### 5. Multi-view MRI and federated-learning experiments
The notebook implements multi-view processing using the sagittal, coronal, and axial MRI planes. It includes federated-learning experiments with multiple simulated clients for different classification targets:
- ACL tear
- Abnormality
- Meniscus tear

### 6. Fuzzy-logic experiments
The notebook explores fuzzy c-means preprocessing and fuzzy-logic-based decision processing for MRI classification. It also contains an experimental fuzzy system using image intensity and texture features.

### 7. Explainability
The repository includes video demonstrations of explainability visualizations, including a Grad-CAM visualization associated with the sagittal MRI view.

## Dataset

The experiments use the **MRNet knee MRI dataset**.

The notebook references the following dataset organization:

```text
MRNet-v1.0/
├── train/
│   ├── sagittal/
│   ├── coronal/
│   └── axial/
├── valid/
│   ├── sagittal/
│   ├── coronal/
│   └── axial/
├── train-acl.csv
├── valid-acl.csv
├── train-abnormal.csv
├── valid-abnormal.csv
├── train-meniscus.csv
└── valid-meniscus.csv
```

MRI volumes are loaded from `.npy` files. The CSV files provide the labels used by the corresponding classification experiments.

**Dataset access:** Obtain the MRNet dataset from its official project page:

https://stanfordmlgroup.github.io/competitions/mrnet/

The dataset is not included in this repository. Please follow the dataset's access conditions and terms of use.

## Installation

The notebook was developed for a Google Colab/Kaggle-style environment and uses Python-based deep-learning libraries.

Install the main dependencies:

```bash
pip install numpy pandas opencv-python pillow scikit-learn
pip install torch torchvision
pip install transformers timm
pip install albumentations scikit-fuzzy scikit-image mahotas
matplotlib
```

If needed, install Matplotlib separately:

```bash
pip install matplotlib
```

Use a compatible PyTorch build for your CUDA version if GPU acceleration is required. The notebook selects CUDA when available in several experiments.

## Running the Notebook

1. Clone this repository:

   ```bash
   git clone https://github.com/ezecon/final-acl.git
   cd final-acl
   ```

2. Open `final_acl.ipynb` in Google Colab or Jupyter Notebook.

3. Download the MRNet dataset and make it accessible to your runtime.

4. Update the dataset path in the notebook. The current notebook contains environment-specific paths such as:

   ```python
   /kaggle/input/mrnet-v1/MRNet-v1.0
   ```

   and:

   ```python
   /content/drive/MyDrive/MRNet-v1.0
   ```

   Replace these paths with the location of your dataset.

5. Check that the required CSV label files and MRI `.npy` files are available.

6. Run the notebook sections in the required order. Some sections define their own datasets, models, and training loops, so execute the relevant setup cells before their associated experiments.

## Explainability Demonstrations

The repository contains two video files:

- **`XAI.mp4`** — General explainability demonstration.
- **`XAI_gradcam_sagittal.mp4`** — Grad-CAM visualization associated with sagittal MRI images.

These videos are provided as visual demonstrations alongside the experimental notebook.

## Technologies

- **Programming language:** Python
- **Deep learning:** PyTorch, Torchvision
- **Transformer models:** Hugging Face Transformers, timm
- **Computer vision:** OpenCV, Pillow
- **Data processing:** NumPy, Pandas
- **Machine learning evaluation:** Scikit-learn
- **Data augmentation:** Albumentations, Torchvision
- **Fuzzy logic:** scikit-fuzzy
- **Texture analysis:** Mahotas, scikit-image
- **Development environment:** Google Colab / Kaggle / Jupyter Notebook

## Notes

- This repository contains research experiments and an experimental notebook rather than a packaged application.
- Dataset files are not included; users must obtain MRNet separately.
- Dataset paths, package versions, and runtime configuration may need to be adjusted before execution.
- The notebook contains multiple experimental sections. Results should be interpreted in the context of the specific configuration and evaluation procedure used in each section.
- Explainability videos are demonstrations and should not, by themselves, be interpreted as clinical validation.

## Disclaimer

This project is intended for academic and research purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical assessment.

## Author

**Md. Econozzaman (ezecon)**

GitHub: https://github.com/ezecon
