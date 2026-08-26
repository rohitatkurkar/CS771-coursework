# Generative Classification and Image Reconstruction using Gaussian Mixture Models

Implementation of a **Generative Multi-Class Classifier** using **Gaussian Mixture Models (GMMs)** trained with the **Expectation-Maximization (EM)** algorithm for handwritten digit recognition on the MNIST dataset.

The project further extends the classifier to perform **classification and reconstruction in the presence of missing pixels**, demonstrating the effectiveness of generative models for handling incomplete data.

---

## Overview

Unlike discriminative classifiers that directly learn decision boundaries, generative classifiers model the probability distribution of each class. In this project, each digit class is represented using a **Gaussian Mixture Model (GMM)** trained via the **Expectation-Maximization (EM)** algorithm.

The learned models are then used for:

- Multi-class handwritten digit classification
- Classification with randomly censored pixels
- Reconstruction of missing pixel values
- Analysis of the effect of the number of Gaussian components

Experiments are performed on the **MNIST handwritten digit dataset**.

---

## Features

- Gaussian Mixture Model implementation from scratch
- Expectation-Maximization (EM) algorithm
- Multi-class generative classification
- Numerically stable log-likelihood computation using Log-Sum-Exp
- Covariance regularization for stable training
- Classification on censored images
- Missing-pixel reconstruction using conditional Gaussian distributions
- Hyperparameter analysis for varying numbers of mixture components

---

## Repository Structure

```text
.
├── Codebase.ipynb          # Complete implementation
├── Report.pdf              # Detailed report and experimental analysis
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
```

### 2. (Recommended) Create a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Using the provided requirements file:

```bash
pip install -r requirements.txt
```

or install manually:

```bash
pip install numpy matplotlib notebook jupyter
```

---

## Dataset

This project uses the **original MNIST handwritten digit dataset**.

Download the following four files:

- `train-images.idx3-ubyte`
- `train-labels.idx1-ubyte`
- `t10k-images.idx3-ubyte`
- `t10k-labels.idx1-ubyte`

These files can be downloaded from the official MNIST website:

http://yann.lecun.com/exdb/mnist/

or from any mirror hosting the original IDX-format dataset.

After downloading, create a folder named `mnist` in the project directory and place the files inside it so that the directory structure becomes:

```text
.
├── Codebase.ipynb
├── Report.pdf
├── requirements.txt
├── README.md
└── mnist/
    ├── train-images.idx3-ubyte
    ├── train-labels.idx1-ubyte
    ├── t10k-images.idx3-ubyte
    └── t10k-labels.idx1-ubyte
```

> **Note**
>
> This project also depends on the `cs771` helper package distributed with the course lecture materials (`lec13.zip`). Ensure the `cs771` folder is present in the project directory (or available on your Python path) before running the notebook.

---

## Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```
Codebase.ipynb
```

Run all cells sequentially.

---

## Results

### Standard MNIST Classification

Best Test Accuracy:

**88.84% (K = 10 Gaussian Components)**

### Classification on Censored Images

Best Test Accuracy:

**78.75% (K = 20 Gaussian Components)**

The project also demonstrates visually meaningful reconstruction of missing pixels using conditional Gaussian inference.

---

## Technologies Used

- Python
- NumPy
- Matplotlib
- Jupyter Notebook

---

## Authors

- Swarnim Verma
- Yatharth Sharma
- Shivansh Yadav
- Ayush Garg
- Siddhant Shekhar

---

## Course

**CS771 – Introduction to Machine Learning**  
Indian Institute of Technology Kanpur

---

## Disclaimer

This repository contains coursework completed as part of **CS771 – Introduction to Machine Learning** at IIT Kanpur and is shared solely for educational and portfolio purposes.
