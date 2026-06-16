# Flower Classification with Transfer Learning using ResNet50

A deep learning project that classifies flower images into five categories using **transfer learning** with a pretrained **ResNet50** model. The project demonstrates dataset engineering, data augmentation, architectural modifications, transfer learning, prediction analysis, and controlled experiments to evaluate the impact of augmentation on model performance. 

## Features

* Automated dataset download and preprocessing
* Data augmentation for improved generalization
* Transfer learning using pretrained ResNet50 weights
* Custom residual block implementation with GELU activation
* Cosine annealing learning rate scheduling
* Training and evaluation pipeline using PyTorch
* Prediction analysis on test samples
* Controlled experiments to compare augmented and non-augmented training

## Dataset

This project uses the **TensorFlow Flower Photos Dataset**, containing five flower classes:

* Daisy
* Dandelion
* Roses
* Sunflowers
* Tulips

The dataset is automatically downloaded and split into:

* **80% Training Set**
* **20% Test Set**

The split is performed programmatically to ensure reproducibility. 

## Data Augmentation

Training images undergo augmentation to improve model robustness and reduce overfitting.

### Training Transformations

* Random resized crop (224 × 224)
* Random horizontal flip
* ImageNet normalization

### Test Transformations

* Resize to 256 pixels
* Center crop to 224 × 224
* ImageNet normalization

Data augmentation is applied only to training data to simulate real-world variations while preserving unbiased evaluation on the test set.  

## Model Architecture

The project uses **ResNet50** pretrained on ImageNet.

### Architectural Modification

A custom residual block was implemented with the following change:

* **GELU activation** replaces ReLU for smoother gradient flow and potentially improved learning dynamics.

Residual connections enable the network to learn residual mappings:

```text
Output = F(x) + x
```

Skip connections help mitigate the vanishing gradient problem and facilitate training of deeper networks.  

## Transfer Learning Strategy

The original fully connected layer of ResNet50 is replaced with a new classification head for five flower classes:

```python
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 5)
```

Using transfer learning enables faster convergence and reduces the amount of training data required compared to training from scratch.  

## Training Configuration

| Parameter          | Value             |
| ------------------ | ----------------- |
| Framework          | PyTorch           |
| Backbone           | ResNet50          |
| Pretrained Weights | ImageNet          |
| Loss Function      | CrossEntropyLoss  |
| Optimizer          | SGD               |
| Learning Rate      | 0.01              |
| Momentum           | 0.9               |
| Scheduler          | CosineAnnealingLR |
| Epochs             | 5                 |
| Batch Size         | 32                |
| Input Size         | 224 × 224         |

The cosine annealing scheduler gradually decreases the learning rate during training to improve convergence.  

## Project Structure

```text
project/
├── AI391_Midterm.ipynb
├── README.md
├── requirements.txt
├── flower_dataset/
│   ├── train/
│   │   ├── daisy/
│   │   ├── dandelion/
│   │   ├── roses/
│   │   ├── sunflowers/
│   │   └── tulips/
│   └── test/
│       ├── daisy/
│       ├── dandelion/
│       ├── roses/
│       ├── sunflowers/
│       └── tulips/
└── outputs/
    ├── training_curves/
    └── prediction_samples/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/flower-classification-resnet50.git

cd flower-classification-resnet50
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Requirements

```text
torch
torchvision
numpy
matplotlib
```

## Usage

Run the training script or notebook:

```bash
python train.py
```

Or open the Jupyter notebook:

```bash
jupyter notebook AI391_Midterm.ipynb
```

The script automatically:

1. Downloads the dataset
2. Splits the dataset into training and testing sets
3. Applies preprocessing and augmentation
4. Trains the ResNet50 model
5. Evaluates predictions on test samples

## Sample Output

```text
Epoch 1/5 | Train Loss: 0.8241 | Train Acc: 0.7314
Epoch 2/5 | Train Loss: 0.4528 | Train Acc: 0.8542
...
```

Prediction analysis:

```text
Sample 1: Actual=daisy, Predicted=daisy → Correct
Sample 2: Actual=roses, Predicted=tulips → Misclassified
```



## Experimental Findings

A controlled experiment compared training with and without data augmentation.

### Observations

* The non-augmented model achieved higher training accuracy initially.
* The augmented model generalized better to unseen data.
* Data augmentation reduced overfitting and improved robustness.

These findings highlight the importance of augmentation in real-world image classification tasks.  

## Future Improvements

* Train for more epochs with early stopping
* Fine-tune deeper layers of ResNet50
* Add additional augmentation techniques
* Evaluate using precision, recall, and confusion matrices
* Experiment with modern architectures such as EfficientNet and Vision Transformers
* Deploy the model as a web application

## Author

**Muhammad Moosa**
Registration No: 2023469

Department of Artificial Intelligence
Faculty of Computer Science and Engineering

## License

This project is intended for academic and educational purposes. Choose an appropriate open-source license before public release.
