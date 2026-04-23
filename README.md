# AG News Text Classification with PyTorch

A clean end-to-end NLP project that trains a neural network to classify English news articles into one of four categories:

- **World**
- **Sports**
- **Business**
- **Sci/Tec**


---

## Project Overview

This repository demonstrates a complete text classification workflow using **PyTorch** and **torchtext**:

- loading and preparing the **AG_NEWS** dataset
- building a vocabulary from training data
- defining a neural network for text classification
- training and validating the model
- saving the best model weights
- running predictions on custom user input

The model is trained on the **AG_NEWS** dataset and predicts one of the four available categories for a given English news-like text.

---

## Tech Stack

- **Python 3.11**
- **PyTorch**
- **torchtext**
- **torchdata**
- **tqdm**

---

## Project Structure

```text
Classifying-Document/
├── artifacts/
│   └── my_model.pth          # saved trained model
├── src/
│   ├── model.py              # model architecture
│   ├── train.py              # training pipeline
│   └── predict.py            # interactive prediction script
├── Classifying Document.ipynb  # original notebook reference
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Dataset

This project uses the **AG_NEWS** dataset provided by `torchtext`.

Each sample contains:

- a **label**
- a **news article text**

### Classes

| Label | Category |
|------:|----------|
| 1 | World |
| 2 | Sports |
| 3 | Business |
| 4 | Sci/Tec |

---

## How the Model Works

The model uses:

- an **EmbeddingBag** layer to convert tokens into dense vector representations
- a **Linear** layer for classification

This is a lightweight but effective baseline model for text classification.

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

Run the training script from the project root:

```bash
python src/train.py
```

What this does:

- loads the AG_NEWS training and test data
- builds the vocabulary
- trains the classifier
- evaluates on validation data during training
- saves the best model to:

```text
artifacts/my_model.pth
```

---

## Test with Your Own Text

After training, run:

```bash
python src/predict.py
```

The script will prompt you to paste your own English text into the terminal.

### Example

```text
Put your text here and press Enter:
> The company reported better-than-expected quarterly earnings and announced a major expansion into new markets.

Your Text:
The company reported better-than-expected quarterly earnings and announced a major expansion into new markets.

Predicted Class: Business
```

---

## Example Use Cases

You can test the model with text related to:

- international politics and diplomacy → **World**
- football, basketball, championships → **Sports**
- companies, profits, markets, stocks → **Business**
- AI, hardware, scientific research, software → **Sci/Tec**


---

## Notes

- The model is trained on **English news text**.
- It always predicts one of the **four AG_NEWS classes**.
- `torchtext` is deprecated, but it still works for this academic/project use case.

