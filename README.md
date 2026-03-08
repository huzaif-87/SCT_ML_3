# Cat vs Dog SVM Classifier

This project solves Task 03 of the internship assignment: Implementing a support vector machine (SVM) to classify images of cats and dogs.

## Dataset

The dataset used for this project is available on Kaggle.

Download it here:

https://www.kaggle.com/datasets/huzaifhussain/cat-and-dog-image-dataset-for-svm-classification

## Approach

To achieve high accuracy and fast training times, we used a two-step approach:

1. **Feature Extraction**: Extracted 1280-dimensional deep image embeddings for each image using a pre-trained `MobileNetV2` (without top layers).
2. **Classification**: Trained a `LinearSVC` from `scikit-learn` on these embeddings.

## Files

- `cat_dog_svm.py`: The script to extract features, scale them, train the SVM, and evaluate it on a validation split.
- `cat_dog_svm_model.pkl`: The saved model and `StandardScaler` (generated after running the script).
- `train/` and `test1/`: contain the dataset (not pushed to GitHub due to size).

## Performance

Achieves ~95-98% accuracy on a held-out validation set.
