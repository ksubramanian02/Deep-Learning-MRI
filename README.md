# Alzheimer's MRI Classification using PyTorch

This project demonstrates an end-to-end deep learning workflow for classifying dementia severity from brain MRI images using PyTorch.

A convolutional neural network (CNN) sorts each 2D image into one of four classes:

- No Dementia (ND)
- Very Mild Dementia (VMD)
- Mild Dementia (MD)
- Moderate Dementia (MoD)

This is an educational project and is not intended for clinical use. The full workflow is in the [notebook](notebook/alzheimers_mri_classification_cnn.ipynb).

## Dataset

[Alzheimer's Classification Dataset](https://www.kaggle.com/datasets/kanaadlimaye/alzheimers-classification-dataset) on Kaggle, with MRI data from [OASIS](https://sites.wustl.edu/oasisbrains/) (Open Access Series of Imaging Studies).

The dataset author stretched the images to 224×224 and split them into training, validation, and test sets. The training set was augmented to two versions of each image, using random flips and rotations of up to 15°.

I removed 21 images with no label and 7 whose filename and label disagreed.

| Split | Images |
|---|---|
| Training | 8,938 |
| Validation | 1,276 |
| Test | 638 |

The classes are heavily imbalanced: about half of the training images are ND and only 1% are MoD.

## Workflow

1. Clean the labels and organize images into class folders
2. Normalize images and create the data loaders
3. Train a CNN (two convolutional and three fully connected layers) with cross-entropy loss and Adam
4. Keep the checkpoint with the lowest validation loss
5. Evaluate on the held-out test set

## Results

### Training and Validation

Validation loss was lowest at epoch 5 of 10, with a validation accuracy of 89.1%. After that, training loss kept falling while validation loss rose, a sign of overfitting. The epoch 5 checkpoint was used for testing.

![Training and validation loss](images/training_loss.png)

### Test Set

Test accuracy is **91.7%** (585/638). Always predicting ND would score 50%.

| Class | Accuracy | Correct |
|---|---|---|
| ND | 90.3% | 288/319 |
| VMD | 94.8% | 218/230 |
| MD | 89.3% | 75/84 |
| MoD | 80.0% | 4/5 |

Most errors are between ND and VMD.

![Confusion matrix](images/confusion_matrix.png)

![Sample predictions](images/sample_predictions.png)

## How to Run

**Prerequisite:** Python 3

**Libraries:** PyTorch, torchvision, NumPy, pandas, Matplotlib, scikit-learn, kagglehub

Install the libraries:

```bash
pip install -r requirements.txt
```

Then open the notebook in Jupyter or VS Code and run all cells. The dataset downloads automatically.

For GPU training, install PyTorch first using the command from [pytorch.org](https://pytorch.org/get-started/locally/). Then open the notebook in Jupyter or VS Code and run all cells. The dataset downloads automatically.
