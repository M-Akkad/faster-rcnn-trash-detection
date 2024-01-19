# Trash Detection with Faster R-CNN

A personal deep-learning project for detecting and classifying litter in images,
video, and a real-time webcam feed. The goal is to help create cleaner, more
sustainable environments by automatically identifying and categorizing waste
using modern object-detection techniques.

## Features

- **Litter detection** , locate trash in a scene using state-of-the-art image recognition.
- **Object classification** , identify and categorize different types of waste.
- **Flexible inference** , run the model on single images, video files, or a live webcam feed.
- **Training utilities** , early stopping to avoid overfitting, plus extensive logging and visualization to track training progress.

## Model & Technologies

- **Faster R-CNN with a ResNet50 backbone** (PyTorch) , the core object-detection model.
- **Custom COCO dataset class** , for loading and processing the annotated data.
- **Early stopping** , to prevent overfitting during training.
- **TensorBoard** , for logging and visualizing the training process.

The model can be trained on both GPU and CPU.

## Dataset

The model was trained on a COCO-format dataset of roughly 7,000 images, including
the annotation file (bounding boxes). The data is split into three parts:
training, validation, and test.

- **Source:** [Roboflow , Trash Detection](https://universe.roboflow.com/trash-dataset-for-oriented-bounded-box/trash-detection-1fjjc) (version `Trash Detection > 2023-07-07 1:33pm`)
- **License:** CC BY 4.0
- **Download:** [dataset (Google Drive)](https://drive.google.com/file/d/1ytzaYs2xvJ1iD98eg3YFNhurO03aJIwy/view?usp=sharing)

Augmentations already applied to the dataset:

- 50% probability of horizontal flip
- 50% probability of vertical flip
- Equal probability of one of these 90° rotations: none, clockwise, counter-clockwise, upside-down
- Random crop between 0% and 25% of the image
- Random rotation between -25° and +25°
- Random shear between -15° and +15° (horizontal and vertical)
- Random brightness adjustment between -20% and +20%
- Random exposure adjustment between -20% and +20%
- Salt-and-pepper noise applied to 2% of pixels

I also cleaned the training set by removing many duplicate / near-identical images.

> After downloading, extract the dataset into the project root as
> `Trash Detection.v14iclean.coco/`, with `train/`, `valid/`, and `test/`
> subfolders that each contain the images and an `_annotations.coco.json` file.
> This matches the paths the training and test notebooks expect.

## Pretrained Weights & TensorBoard Logs

- Saved [model weights (Google Drive)](https://drive.google.com/file/d/1G0y84FpQbJ7G5r0STf5uYSNP706kVtfr/view?usp=sharing)
- Saved [TensorBoard logs (Google Drive)](https://drive.google.com/file/d/12FYbNm-H3qa_z_2iZ-HLf3odTwd8bhjU/view?usp=sharing)

> After downloading the weights, extract them so the checkpoint lives at
> `weights/output-11-01-2024-02-16-52/best_model.pth` , the default `model_path`
> used in the inference and test notebooks. Alternatively, update the `model_path`
> variable at the top of those notebooks to point at your own `.pth` file.

## Repository Structure

| Notebook | Purpose |
| --- | --- |
| [`trash_detection_faster-r-cnn_single_gpu.ipynb`](trash_detection_faster-r-cnn_single_gpu.ipynb) | Fine-tune Faster R-CNN , local machine / single GPU (Python 3.11.5) |
| [`trash_detection_faster-r-cnn_server.ipynb`](trash_detection_faster-r-cnn_server.ipynb) | Fine-tune Faster R-CNN , remote GPU server (Python 3.8.10) |
| [`data_analysis.ipynb`](data_analysis.ipynb) | Dataset exploration and analysis |
| [`inference_test_faster-r-cnn.ipynb`](inference_test_faster-r-cnn.ipynb) | Inference on images, video, and real-time webcam |
| [`test_model.ipynb`](test_model.ipynb) | Test and evaluate the trained model |
| [`install_requirements.ipynb`](install_requirements.ipynb) | Helper to install the requirements |

> **Note:** the datasets, model weights, virtual environments, and training logs
> are intentionally not included in this repository (they are large). Use the
> Google Drive links above to obtain them.

## Installation

There are two versions of the training code: one for a remote GPU server and one
for a local machine.

I recommend creating a fresh virtual environment on the matching Python version
(3.11.5 locally, 3.8.10 on the server) before installing , the pinned
`torch` / `torchvision` CUDA (cu118) wheels are sensitive to the Python version.

Install the requirements with the helper notebook
[`install_requirements.ipynb`](install_requirements.ipynb), or directly with pip:

```python
# Local machine: Python 3.11.5
!pip install -r requirements_local.txt

# Remote GPU server: Python 3.8.10
!pip install -r requirements_server.txt
```

### Check available hardware

Use the following script to check your PyTorch version and which compute
resources are available:

```python
import torch

# Check the PyTorch version
print(f'PyTorch version: {torch.__version__}')

# Check whether any GPUs are available
if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    gpu_devices = [torch.cuda.get_device_name(i) for i in range(num_gpus)]

    print(f"Number of available GPUs: {num_gpus}")
    print("Available GPU devices:")
    for i, gpu in enumerate(gpu_devices):
        print(f"GPU {i}: {gpu}")
else:
    print("No GPUs available on your system.")
```

## Usage , Inference on Images, Video, or Webcam

To run the model, load the trained
[weights](https://drive.google.com/file/d/1G0y84FpQbJ7G5r0STf5uYSNP706kVtfr/view?usp=sharing)
with PyTorch.

Use the following notebooks to test the model on images and/or short videos:

- [`inference_test_faster-r-cnn.ipynb`](inference_test_faster-r-cnn.ipynb)
- [`test_model.ipynb`](test_model.ipynb)

> **Note:** you need to supply your own images or video to run inference.

## Acknowledgements & Sources

This project was inspired by the following resources:

- [Early stopping](https://github.com/Bjarten/early-stopping-pytorch)
- [TensorBoard](https://pytorch.org/docs/stable/tensorboard.html)
- [Faster R-CNN (1)](https://github.com/jwyang/faster-rcnn.pytorch/tree/master)
- [Faster R-CNN (2)](https://www.youtube.com/watch?v=qC4yEiJOJtM&ab_channel=DatumLearning)
- [Faster R-CNN (3)](https://towardsdatascience.com/understanding-and-implementing-faster-r-cnn-a-step-by-step-guide-11acfff216b0)
