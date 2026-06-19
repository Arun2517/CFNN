# CFNN - Closed-Form Neural Network for Microsoft Excel

A Closed-Form Neural Network (CFNN) implementation integrated with **Microsoft Excel** using **Python** and **xlwings**. This project enables users to train and evaluate neural networks directly within Excel without requiring iterative backpropagation.

The network computes the output weights analytically using the **pseudo-inverse**, providing fast and deterministic training suitable for regression and classification tasks.

---

## Features

- 📊 Runs directly from Microsoft Excel
- 🐍 Powered by Python and xlwings
- ⚡ Closed-form learning (No Backpropagation)
- 🧮 Moore-Penrose pseudo-inverse solution
- 📈 Supports regression and classification
- 🔄 Multiple activation functions
- 🚀 Fast model training
- 📋 User-defined Excel functions (UDFs)

---

## Technologies Used

- Microsoft Excel
- Python 3.x
- xlwings
- NumPy
- SciPy
- pandas

---

## Methodology

1. Read input data from Excel.
2. Initialize hidden layer parameters.
3. Compute hidden layer outputs.
4. Apply the selected activation function.
5. Compute output weights using the Moore-Penrose pseudo-inverse.
6. Return predictions and performance metrics to Excel.

The output weights are computed as:

\[
W = H^{+}Y
\]

where:

- **H** = Hidden layer output matrix
- **H⁺** = =pseudo-inverse of H
- **Y** = Target matrix

---

## Supported Activation Functions

- Sigmoid
- Tanh
- ReLU
- Leaky ReLU
- ELU
- Swish
- Softplus
- Mish
- GELU
- Sin
- Gaussian
- Identity

---


---

## Requirements

- Microsoft Excel (Windows)
- Python 3.10 or later
- xlwings
- NumPy
- pandas
- SciPy

Install the required packages:

```bash
pip install -r requirements.txt
```

or

```bash
pip install xlwings numpy pandas scipy
```

---

## Getting Started

1. Clone the repository.

```bash
git clone https://github.com/Arun2517/CFNN.git
```

2. Install the required Python packages.

3. Open the Excel workbook (`.xlsm`).

4. Configure xlwings.

5. Use the provided Excel functions or buttons to train and evaluate the model.

## Using the Excel Function

This project uses **xlwings Lite** to expose the pseudo-inverse computation as an Excel User-Defined Function (UDF).

### Install xlwings Lite

1. Open **Microsoft Excel**.
2. Go to **Add-ins**.
3. Search for **xlwings Lite**.
4. Install the add-in.

### Create the UDF

Paste the following Python code into the xlwings module:

```python
from xlwings import func
import numpy as np

@func
def pinv(A):
    A = np.array(
        [[0 if x is None else float(x) for x in row] for row in A],
        dtype=float
    )

    return np.linalg.pinv(A).tolist()
```

Once saved, the function becomes available in Excel.

### Usage

Select an output range with the appropriate dimensions and enter:

```excel
=PINV(A1:C5)
```

The function returns the Moore–Penrose pseudo-inverse of the selected matrix.

---

## Example Excel Workflow

Input Data → Excel Worksheet

↓

Call CFNN Function

↓

Python (xlwings)

↓

Closed-Form Training

↓

Prediction

↓

Results Returned to Excel

---

## Applications

- Regression
- Binary Classification
- Multi-class Classification
- Scientific Computing
- Educational Demonstrations
- Rapid Machine Learning Prototyping

---

## Advantages

- No gradient descent
- No learning rate tuning
- Deterministic solution
- Very fast training
- Excel-friendly interface
- Suitable for non-programmers

---

## Future Enhancements

- Additional activation functions
- Ensemble CFNN
- Deep CFNN
- Model visualization in Excel
- Hyperparameter selection tools
- GPU acceleration

---

## Citation

If you use this project in your research, please cite:

```
Arun G.
CFNN: Closed-Form Neural Network for Microsoft Excel using xlwings.
GitHub Repository.
https://github.com/Arun2517/CFNN
```

---

## Author

**Arun G**

---

