# Vehicle Registration Plate Detection (Detectron2 + RetinaNet)

Single-class object detection of vehicle registration plates, fine-tuning a
COCO-pretrained RetinaNet (ResNet-50 FPN, 3x) with Detectron2.

## Introduction
Object detection locates objects in an image and draws a bounding box around
each one. This project detects vehicle registration plates in images and video.

## Data
- Open Images based dataset, one class: Vehicle registration plate
- 5308 training images (7761 plate instances) and 386 validation images
- Labels are `.txt` files with boxes in `xmin ymin xmax ymax` format
- Download: https://www.dropbox.com/s/k81ljpmzy3fgtx9/Dataset.zip?dl=1
  (downloaded and unzipped automatically in the notebook)

## Installation

Detectron2 is **not** listed in `requirements.txt`, because it must be built
against the PyTorch version already installed. Install the other packages
first, then Detectron2.

### Option 1: Google Colab (recommended)
1. Open the notebook with the badge below and select **Runtime → Change runtime type → GPU**.
2. Run the install cell:
   ```bash
   !pip install pycocotools
   !pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
   ```
3. **Restart the runtime** if Colab asks, then run the remaining cells.

### Option 2: Local machine (Linux or macOS, NVIDIA GPU recommended)
```bash
# 1. Create and activate an environment
python -m venv venv
source venv/bin/activate

# 2. Install PyTorch first (pick the command for your CUDA version from pytorch.org)
pip install torch torchvision

# 3. Install the other requirements
pip install -r requirements.txt

# 4. Install Detectron2 (needs PyTorch from step 2 already installed)
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```
Detectron2 does not officially support Windows. On Windows, use Colab or WSL2.

To check the install:
```python
import detectron2
print(detectron2.__version__)
```

## Method
- Detectron2 `COCO-Detection/retinanet_R_50_FPN_3x`, fine-tuned from COCO weights
- Training: batch size 4, base LR 0.001, <MAX_ITER> iterations
- Augmentation: multi-scale resize (640-800) and horizontal flip
- Evaluation: COCOEvaluator on the validation set

## Results
| Metric | Value |
|---|---|
| AP | XX |
| AP50 | XX |
| AP75 | XX |

### Ground Truth
Validation images with the ground-truth bounding boxes drawn from the label files.

![Ground Truth](images/gt.png)

### Prediction
Predictions of the trained RetinaNet model on validation images.

![Prediction After Training](images/prediction.png)

## Video demo
Output video with detected registration plates: <https://youtu.be/ZhdwpufST4U>

## Run it
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VyashuS/vehicle-plate-detection-retinanet/blob/main/vehicle_plate_detection.ipynb)

## Tech stack
Python, PyTorch, Detectron2, OpenCV, pycocotools
