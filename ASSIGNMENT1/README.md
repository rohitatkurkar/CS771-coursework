# Stochastic Dual Coordinate Maximization (SDCM) for Support Vector Machines

Implementation and analysis of the **Stochastic Dual Coordinate Maximization (SDCM)** algorithm for training linear Support Vector Machines (SVMs). This project focuses on debugging an incorrect implementation of SDCM, validating primal-dual convergence, and analyzing the impact of optimization hyperparameters on model performance.

---

## Overview

Support Vector Machines can be trained by solving either the primal or dual optimization problem. This project implements the **Stochastic Dual Coordinate Maximization (SDCM)** algorithm for efficiently solving the dual formulation of a linear SVM.

Starting from an intentionally flawed implementation, the objectives were to:

- Identify and correct implementation bugs
- Validate convergence of the optimization algorithm
- Verify strong duality by comparing primal and dual objectives
- Analyze the influence of optimization parameters on training behavior and accuracy

Experiments were conducted using the **32-bit Arbiter Physical Unclonable Function (APUF)** Challenge–Response dataset.

---

## Features

- Implementation of linear SVM using SDCM
- Identification and correction of optimization bugs
- Tracking of primal and dual objective values
- Verification of strong duality
- Hyperparameter analysis
- Performance evaluation on Arbiter PUF data

---

## Repository Structure

```text
.
├── Codebase.ipynb          # Notebook containing the complete implementation
├── APUF_CRP.txt            # Training dataset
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

If a `requirements.txt` file is present:

```bash
pip install -r requirements.txt
```

Otherwise install manually:

```bash
pip install numpy matplotlib scikit-learn notebook jupyter
```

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

The corrected implementation successfully:

- Achieves **95–96%** classification accuracy using the default configuration.
- Reaches **99.02%** accuracy after hyperparameter tuning.
- Demonstrates convergence of both primal and dual objectives.
- Verifies strong duality at convergence.

Experiments include analysis of:

- Regularization parameter (C)
- Coordinate update strategies
- Initialization methods
- Optimization horizon
- Training set size
- Randomness in coordinate selection

---

## Technologies Used

- Python
- NumPy
- Matplotlib
- scikit-learn
- Jupyter Notebook

---

## Authors

- Swarnim Verma
- Yatharth Sharma
- Shivansh Yadav
- Ayush Garg
- Siddhant Shekhar
- Suvid Goel

---

## Course

**CS771 – Introduction to Machine Learning**  
Indian Institute of Technology Kanpur

---

## Disclaimer

This repository contains coursework completed as part of CS771 at IIT Kanpur and is shared solely for educational and portfolio purposes.
