# Semi-Parametric Kernel Regression & XOR Arbiter PUF Decoding

Implementation of solutions for the CS771 Machine Learning Major Assignment involving **Kernel Methods** and **Hardware Security**.

The repository contains implementations for:

- Semi-Parametric Kernel Regression
- XOR Arbiter Physical Unclonable Function (PUF) Delay Recovery

---

## Overview

This project consists of two independent machine learning problems.

### Semi-Parametric Kernel Regression

A custom kernel is derived to transform a semi-parametric regression model into a standard **Kernel Ridge Regression** problem.

### XOR Arbiter PUF Decoding

Given a learned linear model of a 2-XOR Arbiter PUF, the goal is to recover the underlying physical delays using efficient rank-one matrix decomposition techniques.

---

## Features

### Kernel Regression

- Custom polynomial kernel
- Kernel Ridge Regression
- Hyperparameter tuning

### XOR Arbiter PUF

- Rank-one decomposition
- Delay recovery
- Analytical reconstruction
- Anchor-based factorization

---

## Repository Structure

```text
.
├── submit.py
├── Evaluate_metrics.ipynb
├── report.pdf
├── public_*.txt
├── secret_*.txt
├── requirements.txt
└── README.md
```

---

## Installation

### Clone the repository

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
```

### Create a virtual environment (recommended)

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

or

```bash
pip install numpy scipy scikit-learn matplotlib notebook jupyter
```

---

## Running the Project

Launch Jupyter Notebook

```bash
jupyter notebook
```

Open

```
Evaluate_metrics.ipynb
```

The final implementation submitted for evaluation is contained in

```
submit.py
```

---

## Results

### Semi-Parametric Regression

- Best polynomial degree: **3**
- Selected coefficient: **10**

### XOR Arbiter PUF

- Accurate recovery of physical delays
- Deterministic rank-one decomposition
- Machine-precision reconstruction

---

## Technologies

- Python
- NumPy
- SciPy
- scikit-learn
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

CS771 – Introduction to Machine Learning  
Indian Institute of Technology Kanpur

---

## Disclaimer

This repository contains coursework completed as part of CS771 at IIT Kanpur and is shared for educational and portfolio purposes.
