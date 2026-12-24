# Galaxy Zoo Classification
### _Classifying galaxies by their shape using a hierarchy of Vision Transformers_

Can you tell whether a spiral galaxy has a bar running through its centre? Before we look for a bar, we first need to decide whether we're looking at a spiral galaxy.

![One example of each of the ten Galaxy10 DECaLS classes](docs/figures/galaxies.png)

## Table of Contents

- [Introduction](#introduction)
- [Data Pre-processing](#data-pre-processing)
- [Hierarchical Classification](#hierarchical-classification)
- [Model Training](#model-training)
- [Results](#results)
- [Running the Notebook](#running-the-notebook)

## Introduction

In [this tutorial](galaxy_zoo_classification.ipynb), I split the task of classifying galaxies into a series of smaller questions. Each answer determines which model sees the image next. Five models work together to predict one of ten classes, achieving **83.7% accuracy** on 3,548 test images.

## Data Pre-processing

The [Galaxy10 DECaLS dataset](https://astronn.readthedocs.io/en/latest/galaxy10.html) contains 17,736 colour images, each measuring 256 × 256 pixels. I set aside 20% of the images for testing and used 20% of the remaining images for validation. Stratifying both splits kept the proportions of the ten classes similar across all three sets.

I resized the images to 224 × 224 pixels to match the input size of the Vision Transformer. A galaxy's orientation in a photograph doesn't change its class, so I randomly rotated and flipped the training images. I also varied the brightness, contrast, saturation and hue.

## Hierarchical Classification

![Decision tree showing how five classifiers arrive at ten galaxy classes](flowchart.png)

1. **Level 1** · Is the galaxy disturbed? If it is, we have our prediction.
2. **Level 2** · Is it merging, smooth, spiral or edge-on? Merging galaxies receive their final label here.
3. **Level 3** · One of three specialist models makes the final prediction.

| Galaxy type | What does the specialist look for? |
| --- | --- |
| Smooth | Is the galaxy round, cigar shaped or somewhere in between? |
| Spiral | Does it have a central bar? If there's no bar, are the arms tightly or loosely wound? |
| Edge-on | Is there a bulge at the centre? |

## Model Training

I fine-tuned five copies of [Google's Vision Transformer](https://huggingface.co/google/vit-base-patch16-224-in21k), pre-trained on ImageNet-21k. Each model has its own classification head and trains on the images relevant to its question. For example, the edge-on model only sees edge-on galaxies during training.

I used a batch size of 16 and trained for up to 10 epochs, evaluating each model after every epoch. The notebook includes training curves and attention maps for exploring which parts of an image each model focuses on.

## Results

The distinction between training and testing matters here. During training we know which galaxies are spirals. At test time, the first two models have to work that out before the spiral model ever sees the image.

![Confusion matrix showing the fraction of each true class assigned to each predicted class](docs/figures/confusion-matrix.png)

The models correctly identified **95.7%** of edge-on galaxies with a bulge, but only **30.1%** of disturbed galaxies. Once a disturbed galaxy passes through Level 1 undetected, none of the later models can recover that label. The [notebook](galaxy_zoo_classification.ipynb) compares disturbed galaxies with loose spirals side by side to explore why they're difficult to tell apart.

## Running the Notebook

To explore the results without training the models, open [galaxy_zoo_classification.ipynb](galaxy_zoo_classification.ipynb) and view the saved outputs.

To train the models yourself, download `Galaxy10_DECals.h5` from [astroNN](https://astronn.readthedocs.io/en/latest/galaxy10.html) and place it alongside the notebook. From the repository directory, create a fresh environment with Conda.

```bash
conda create -n galaxy-zoo python=3.11 -y
conda activate galaxy-zoo
python -m pip install torch==2.6.0 torchvision==0.21.0 transformers==4.49.0 accelerate==1.4.0 jupyterlab numpy pandas h5py pillow scipy scikit-learn seaborn matplotlib tqdm
jupyter lab galaxy_zoo_classification.ipynb
```

Run the cells in order. The first run downloads the pre-trained weights from Hugging Face. A GPU is recommended for training. The notebook saves the five fine-tuned models locally.
