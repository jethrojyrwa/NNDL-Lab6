# AI Poetry Generator - Streamlit App

This is a Streamlit web application that implements an LSTM-based neural network for generating creative poetry.

## Features

- **Data Preparation**: Upload and preprocess poetry datasets
- **Model Training**: Train LSTM models with customizable hyperparameters
- **Poetry Generation**: Generate creative poetry from seed phrases

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Running the App

Run the Streamlit app with:
```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## How to Use

### 1. Data Preparation
- Upload the `PoetryFoundationData.csv` file
- Click "Preprocess Data" to clean and prepare the text corpus

### 2. Model Training
- Adjust hyperparameters (sequence length, LSTM units, dropout rate, etc.)
- Click "Train Model" to train the LSTM network
- View training metrics and history

### 3. Generate Poetry
- Enter a seed phrase (3-5 words recommended)
- Select how many words to generate
- Click "Generate Poetry" to create new verses
- Try the pre-defined examples for inspiration

## Model Architecture

- **Embedding Layer**: Converts words to dense vectors
- **LSTM Layers**: 1 or 2 layers for sequence learning
- **Dropout Layer**: Prevents overfitting
- **Dense Output Layer**: Predicts next word probabilities

## Hyperparameters

You can adjust:
- Sequence Length (3-10)
- LSTM Units (64-256)
- Dropout Rate (0.1-0.5)
- Embedding Dimension (50-200)
- Number of LSTM Layers (1-2)
- Training Epochs (5-30)
- Training Data Subset Size

## Dataset

The app works with the Poetry Foundation dataset available on Kaggle:
https://www.kaggle.com/datasets/tgdivy/poetry-foundation-poems

## Requirements

- Python 3.8+
- TensorFlow 2.15+
- Streamlit 1.28+
- Pandas 2.0+
- NumPy 1.24+

## Notes

- Training may take several minutes depending on hyperparameters and dataset size
- The generated poetry quality depends on training data and model configuration
- Experiment with different seed phrases and hyperparameters for best results
