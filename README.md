# Explainable Multi-View Deep Learning for ACL Tear Detection

A research project exploring deep learning approaches for knee MRI analysis, with an emphasis on anterior cruciate ligament (ACL) tear detection using multi-view MRI data.

The repository includes experiments with neural-network baselines, convolutional architectures, squeeze-and-excitation (SE) variants, Vision Transformers, transfer-learning models, federated-learning workflows, and fuzzy-logic-based processing. It also includes video demonstrations of explainability visualizations.

## Repository Contents

| File | Description |
|---|---|
| `final_acl.ipynb` | Main experimental notebook containing model implementations and experiments for MRI-based classification. |
| `XAI.mp4` | Explainability visualization video. |
| `XAI_gradcam_sagittal.mp4` | Grad-CAM explainability visualization for sagittal MRI slices. |
| `output_data/gradcam_images_1.webp` | Original Grad-CAM image showing broad activation over the femoral articular region. |
| `acl_xai_assets/gradcam_image_2.webp` | Original Grad-CAM image showing a more focal response near the central joint region. |
| `acl_xai_assets/gradcam_image_3.webp` | Original Grad-CAM image showing a localized activation region within the displayed slice. |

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

This repository includes three original Grad-CAM heatmap images and two original MP4 demonstrations. The images and videos are retained as supplied; no synthetic or AI-generated visual material is used.

### Interpretation of the three Grad-CAM images

Grad-CAM overlays are used to visualize image regions that contribute relatively strongly to a model's selected class score. In the supplied color maps, warm colors (red/yellow) indicate stronger relative activation, while cooler colors (cyan/blue) indicate weaker relative activation. These colors represent relative model activation, not tissue damage, probability, or a clinical severity scale.

- **`output_data/gradcam_images_1.webp` — Broad activation over the femoral articular region.** The strongest warm-colored response occupies a broad area over the rounded femoral condyle, with activation extending toward the adjacent joint space and surrounding tissues. This indicates that features across a relatively large portion of the femoral-side joint region contribute to the displayed prediction. It does not establish that the femoral condyle itself is injured or that the ACL is torn.
- **`acl_xai_assets/gradcam_image_2.webp` — More focal activation near the central joint region.** The heatmap contains a concentrated red/pink response around the central knee-joint/intercondylar area, with a surrounding yellow-green transition and lower activation farther away. This location is anatomically relevant to ACL assessment because the ACL lies within the intercondylar region; however, the overlay also covers neighbouring structures and cannot be interpreted as an ACL-specific segmentation or direct visualization of a tear.
- **`acl_xai_assets/gradcam_image_3.webp` — Localized activation with surrounding lower-response regions.** The third overlay shows a compact warm-colored activation zone within the central portion of the displayed MRI slice, surrounded by a broader yellow/green region and predominantly blue areas at the periphery. It demonstrates that the model's response is spatially non-uniform and concentrated in a subset of the image. The precise anatomical structure should not be named from this cropped heatmap alone without checking the corresponding unmodified MRI slice and its orientation.

### Video demonstrations

- **`acl_xai_assets/XAI.mp4` — General XAI demonstration.** The video presents Grad-CAM overlays across multiple knee MRI images/slices. The activation distribution changes between frames: some frames show broader responses around the femoral condyle, while others show more localized responses near the joint line and central joint region. This illustrates that the model's spatial response is slice-dependent rather than fixed to one image location.
- **`acl_xai_assets/XAI_gradcam_sagittal.mp4` — Sagittal Grad-CAM demonstration.** This video shows a sequence of sagittal knee MRI slices with Grad-CAM overlays. The warm activation regions vary across the sequence and appear over the femoral condyle, adjacent joint space, and central/intercondylar region. The sequence provides a view of how model activation changes across sagittal slices and highlights the regions contributing to the prediction in each slice.

### Interpretation and limitations

The visualizations provide qualitative evidence of where the model is responding within the MRI images. They can support an interpretability discussion by showing whether activation occurs in anatomically relevant joint regions. However, Grad-CAM is a coarse, class-discriminative localization method: a highlighted region indicates influence on the model output, not a confirmed anatomical abnormality. A hotspot does not prove ACL disruption, identify tear grade, or establish diagnostic correctness. The heatmaps should therefore be interpreted alongside the original MRI, the ground-truth label, the model prediction, and expert radiological assessment. The displayed color scale is relative to each visualization unless a common normalization procedure is explicitly documented; intensities should not be compared quantitatively across different images or videos without such standardization.

### Suggested manuscript wording

The model's decision process was qualitatively examined using Grad-CAM overlays on knee MRI slices. Across the three representative examples, high-activation responses were observed over the femoral articular region and around the central knee-joint/intercondylar region, while peripheral regions generally exhibited lower activation. The activation patterns differed between images, indicating that the model relied on slice-specific spatial features rather than a single fixed location. In the video demonstrations, the heatmaps changed across successive MRI slices, showing the variation in model response through the displayed image sequence. These findings suggest that the classifier attends to regions relevant to knee-joint assessment. Nevertheless, Grad-CAM highlights features contributing to the predicted class and should not be interpreted as direct localization of an ACL tear or as independent clinical evidence.

### Suggested figure captions

- **Figure X.** Grad-CAM visualization of a knee MRI slice showing broad high-activation responses over the femoral articular region and adjacent joint structures. Warm colors indicate stronger relative model activation; cool colors indicate weaker relative activation.
- **Figure Y.** Grad-CAM visualization showing a more localized high-activation response around the central knee-joint/intercondylar region, with activation decreasing toward surrounding tissues. The highlighted area represents model attention and is not an anatomical segmentation of the ACL.
- **Figure Z.** Grad-CAM visualization demonstrating a localized activation region within the displayed knee MRI slice, surrounded by areas of lower relative activation. Anatomical attribution should be made with reference to the original MRI slice and its imaging orientation.
- **Supplementary Video S1.** General Grad-CAM demonstration showing changes in model activation across multiple knee MRI images/slices.
- **Supplementary Video S2.** Sagittal Grad-CAM demonstration showing slice-wise changes in activation across sagittal knee MRI images.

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

**Econozzaman (ezecon)**

GitHub: https://github.com/ezecon
