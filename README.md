# Face and Digit Recognition

Two small, independent computer-vision projects bundled together:

1. **Face Recognition** — Eigenface-style face recognition using SVD (Singular Value Decomposition) on raw pixel data, implemented from scratch with NumPy.
2. **Digit Recognition** — Handwritten digit classification (MNIST) using a Convolutional Neural Network built with Keras/TensorFlow.

---

## Project Structure

```
Face_and_digit_recognition/
├── Face_and_digit_recognition.pdf     # Project report
│
├── Face_recognition/
│   ├── main.py                        # SVD-based face recognition pipeline
│   ├── Dataset/                       # Training face images (e.g. "1-05.jpg")
│   └── Testset/                       # Test face images (add this yourself, see below)
│
└── Digit_recogniton/
    ├── Handwrittendigit.py            # CNN training + prediction script
    ├── train.csv                      # MNIST training data (Kaggle format)
    ├── sample_submission.csv          # Sample Kaggle submission format
    ├── predictions.csv                # Generated predictions (output)
    ├── model_architecture.json        # Saved model architecture
    └── model_weights.weights.h5       # Saved model weights
```

## Requirements

- Python 3.9+
- See `requirements.txt` for Python packages

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 1. Face Recognition

Located in `Face_recognition/`. Recognizes a test face by projecting it (and the training set) into a subspace computed via SVD, then finding the closest match by Euclidean distance — a simplified Eigenfaces approach.

**Dataset naming convention:** files are named `<personId>-<imageId>.jpg` (e.g. `15-12.jpg` = person 15, image 12). Accuracy is computed by matching the predicted person ID to the true person ID.

### Setup
1. Place training images in `Face_recognition/Dataset/`.
2. Create a `Face_recognition/Testset/` folder and place the images you want to test/identify inside it.

### Run
```bash
cd Face_recognition
python main.py
```

The script will, for each test image:
- Load and normalize the training set
- Compute SVD and project images into the resulting subspace
- Predict the closest matching training image
- Display a side-by-side plot of the test image vs. the predicted match
- Print the overall recognition accuracy at the end

---

## 2. Digit Recognition

Located in `Digit_recogniton/`. Trains a CNN (2 conv layers + max pooling + dense layers with dropout) on the Kaggle MNIST-style `train.csv` dataset to classify handwritten digits (0–9).

> **Note:** `Handwrittendigit.py` currently contains hard-coded local file paths for `train.csv` / `test.csv` (from the original author's machine). Update the paths in `get_mnist_data()` and `get_mnist_test_data()` to point to the CSV files in this folder before running, e.g.:
> ```python
> data = pd.read_csv('train.csv')
> ```

### Run
```bash
cd Digit_recogniton
python Handwrittendigit.py
```

The script will:
- Load and normalize the MNIST training data
- Build and train the CNN for 10 epochs (loading existing weights if `model_weights.weights.h5` is present)
- Evaluate on a held-out validation split
- Save the trained architecture (`model_architecture.json`) and weights (`model_weights.weights.h5`)
- Run predictions on the test set and write them to `predictions.csv`
- Display a grid of sample predictions

---

## Report

See `Face_and_digit_recognition.pdf` for the full write-up, methodology, and results.

## License

Add a license of your choice (e.g. MIT) if you plan to share this repository publicly.
