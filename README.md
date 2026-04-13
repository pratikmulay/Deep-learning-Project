# Skin Lesion Classifier — HAM10000

## 1. Problem Statement
Skin cancer, particularly melanoma, is highly curable if detected in its early stages. However, manual diagnosis from dermoscopy images is time-consuming and requires specialized dermatological expertise. Automating this process using computer vision presents a significant opportunity to assist clinicians. 

The major technical hurdle in clinical datasets like HAM10000 is **severe class imbalance**—benign lesions vastly outnumber dangerous ones. This project addresses this challenge by building an automated, interpretable image classification pipeline that categorizes dermoscopy images into seven distinct lesion types, utilizing class weights to ensure rare, life-threatening conditions are not missed.

## 2. Tech Stack
* **Language:** Python 3
* **Deep Learning Framework:** PyTorch, Torchvision
* **Model Architecture:** ResNet18 (Pre-trained on ImageNet)
* **Data Processing:** Pandas, NumPy, scikit-learn
* **Visualization:** Matplotlib, Seaborn, Grad-CAM (`pytorch-grad-cam`)
* **Environment:** Google Colab (GPU accelerated)

## 3. Features
* **Transfer Learning:** Utilizes a pre-trained ResNet18 model, freezing the early layers to leverage existing feature extraction while fine-tuning the final classification layer for our specific 7 classes.
* **Imbalance Handling:** Implements a class-weighted `CrossEntropyLoss` function. The model is penalized heavily for misclassifying rare and dangerous classes, prioritizing clinical recall.
* **Robust Data Augmentation:** Artificially expands the training dataset using random flips, rotations, and color jittering to prevent the model from memorizing exact images.
* **Clinical Explainability:** Integrates Grad-CAM (Gradient-weighted Class Activation Mapping) to overlay heatmaps on images, visually demonstrating the specific lesion features driving the model's predictions.
* **Single-Image Inference:** Includes a dedicated evaluation pipeline to quickly generate predictions and probability breakdowns for new, unseen images.

## 4. How to Run in Google Colab

### Dataset Requirement
This project uses the **HAM10000 Dataset** (Human Against Machine with 10,000 training images).

### Step-by-Step Instructions

1. **Download the Dataset Manually:**
   * Go to Kaggle: [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection)
   * Download the following three files to your local machine:
     * `HAM10000_images_part_1.zip`
     * `HAM10000_images_part_2.zip`
     * `HAM10000_metadata.csv`

2. **Set Up Google Colab:**
   * Open your Google Colab notebook (`skin_lesion_classifier.ipynb`).
   * Enable the GPU: Go to **Runtime > Change runtime type > Hardware accelerator > GPU (T4)**.
   * Open the **Files** pane on the left sidebar.
   * Click "Upload to session storage" and upload all three downloaded files (`part_1.zip`, `part_2.zip`, and the `metadata.csv`). Wait for the upload circles to complete.

3. **Extract and Organize the Data:**
   * Add a new code cell at the top of your notebook and run the following script to organize the files exactly where the model expects them:
   
   ```python
   import os
   import shutil

   # Create the target directory
   os.makedirs('/content/ham10000', exist_ok=True)

   print("Unzipping images...")
   !unzip -q -o /content/HAM10000_images_part_1.zip -d /content/ham10000
   !unzip -q -o /content/HAM10000_images_part_2.zip -d /content/ham10000

   print("Moving metadata...")
   if os.path.exists('/content/HAM10000_metadata.csv'):
       shutil.move('/content/HAM10000_metadata.csv', '/content/ham10000/HAM10000_metadata.csv')
       
   print("Dataset is ready!")
