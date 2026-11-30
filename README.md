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
- Download: <your Dropbox link from the notebook>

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

![Inference In Ground Truth](images/gt.png)
![Prection After Training](images/prediction.png)

## Video demo
<https://youtu.be/ZhdwpufST4U>

## Run it
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VyashuS/vehicle-plate-detection-retinanet/blob/main/vehicle_plate_detection.ipynb)

## Tech stack
Python, PyTorch, Detectron2, OpenCV
