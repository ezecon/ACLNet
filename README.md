# Explainable Multi-View Deep Learning for ACL Tear Detection

A research project exploring deep learning approaches for knee MRI analysis, with an emphasis on anterior cruciate ligament (ACL) tear detection using multi-view MRI data.

The repository includes experiments with neural-network baselines, convolutional architectures, squeeze-and-excitation (SE) variants, Vision Transformers, transfer-learning models, federated-learning workflows, and fuzzy-logic-based processing. It also includes video demonstrations of explainability visualizations.

## Repository Contents

| File | Description |
|---|---|
| `final_acl.ipynb` | Main experimental notebook containing model implementations and experiments for MRI-based classification. |
| `XAI.mp4` | General knee-MRI explainability video showing Grad-CAM-style activation overlays across displayed MRI slices. |
| `XAI_gradcam_sagittal.mp4` | Sagittal-view Grad-CAM video showing activation overlays across sagittal knee MRI slices. |
| `acl_readme_assets/xai_gradcam_example_1.webp` | Original user-provided XAI/Grad-CAM screenshot (first example). |
| `acl_readme_assets/xai_gradcam_example_2.webp` | Original user-provided XAI/Grad-CAM screenshot (second example). |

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

## Explainability Demonstrations (Grad-CAM)

This repository includes two original video demonstrations and two original screenshots. The images below are the supplied MRI/heatmap outputs; no synthetic or newly generated medical images are used in this documentation.

### 1. General XAI video — `XAI.mp4`

The video displays knee MRI images with a colored activation map superimposed on the scan. Across the displayed frames, the strongest warm-colored responses (red/orange) occur in different parts of the knee joint, including regions around the femoral and tibial articular surfaces and the central joint/intercondylar area. The activation pattern changes from slice to slice, indicating that the model response is spatially dependent on the MRI content being displayed.

The blue/purple regions show comparatively lower activation, while green/cyan/yellow indicate intermediate responses. These colors should be interpreted as relative activation intensity within the displayed heatmap, not as tissue types, disease severity, or a probability scale. The video therefore illustrates which image regions contribute more strongly to the model's output for the displayed input; it does not, by itself, establish that a highlighted structure is torn.

### 2. Sagittal Grad-CAM video — `XAI_gradcam_sagittal.mp4`

This video focuses on sagittal knee MRI slices. The heatmap overlays show stronger responses around the femoral condyle, tibial plateau, joint space, and central/intercondylar region in the displayed slices. As the video advances through the sagittal images, the location and extent of the highlighted regions change. This is expected when different slices expose different anatomical structures and when the model's activation is calculated for each displayed input.

The central/intercondylar region is anatomically relevant to ACL assessment because the ACL courses between the femur and tibia through this region. However, the heatmap also covers adjacent joint structures. It should therefore be described as model attention in an ACL-relevant region, not as direct visualization or segmentation of the ACL itself.

### 3. Original screenshot examples

**Example 1**

![Original XAI Grad-CAM screenshot 1](acl_readme_assets/xai_gradcam_example_1.webp)

The first screenshot shows a broad high-activation area (red) over much of the femoral condyle/articular region, with a surrounding transition through yellow, green, and cyan. This indicates that the model response is distributed across a relatively broad region rather than being confined to a thin ACL-shaped structure.

**Example 2**

![Original XAI Grad-CAM screenshot 2](acl_readme_assets/xai_gradcam_example_2.webp)

The second screenshot shows a more localized red/orange response near the central knee-joint/intercondylar area, with lower activation over much of the surrounding tissue. This region is relevant to ACL assessment, but the displayed activation also includes neighboring structures and cannot be taken as proof of an ACL tear.

### 4. How to interpret the heatmaps

| Heatmap color | Interpretation |
|---|---|
| Red / orange | Relatively strongest model activation |
| Yellow | High-to-intermediate activation |
| Green | Intermediate activation |
| Cyan / blue | Relatively weaker activation |
| Dark blue / purple | Lowest displayed activation |

The color scale is a visualization of relative model activation. It is not a calibrated diagnostic confidence score and should not be interpreted as a clinical severity map.

### 5. Scientific interpretation and limitations

Grad-CAM provides a coarse, class-conditioned localization of image features that influence a model prediction. It is useful for examining whether a model uses anatomically plausible regions, but it has important limitations:

- A highlighted region is not necessarily the ACL; activation can include the femoral condyle, tibial plateau, joint space, menisci, surrounding soft tissue, or other correlated structures.
- Grad-CAM does not segment or measure a tear and cannot independently confirm an ACL injury.
- A visually plausible heatmap does not prove that the prediction is correct or that the model has learned the intended pathology rather than a correlated feature.
- The displayed colors are relative activation values, not probabilities or diagnostic certainty.
- The supplied videos/screenshots should be treated as qualitative demonstrations. Quantitative XAI validation would require a defined evaluation protocol and, ideally, expert anatomical annotations or comparison with radiologist-identified ACL regions.

For a stronger thesis evaluation, show representative true-positive, true-negative, false-positive, and false-negative cases; include the original MRI beside each overlay; and report whether activation overlaps expert-marked ACL/intercondylar regions. Do not claim anatomical localization accuracy unless it has been measured.

**Implementation note:** The uploaded `final_acl.ipynb` notebook was inspected for Grad-CAM-related code terms, but no clearly identifiable Grad-CAM implementation cell was found. The videos are therefore documented here as supplied explainability demonstrations; the README does not claim that the notebook itself reproduces them. If the visualization was generated in another script or notebook, add that source and its exact model/layer configuration to the repository for reproducibility.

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
