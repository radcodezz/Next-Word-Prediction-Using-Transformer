# Transformer-Based Conversational Text Generator

A Transformer-based next-word prediction model built from scratch using **PyTorch** and trained on the **DailyDialog** conversational dataset. The model predicts the next word in a sentence by learning contextual relationships through self-attention and generates text using Top-k sampling with temperature-based decoding.

---

## 📖 Project Overview

Language models are the foundation of modern conversational AI systems. Traditional sequence models such as LSTMs process text sequentially, making it difficult to efficiently capture long-range dependencies.

This project replaces an LSTM-based architecture with a **Transformer Encoder**, which uses **multi-head self-attention** and **positional encoding** to better understand context within a sentence.

The model is trained on the **DailyDialog** dataset and generates conversational text by predicting one word at a time in an autoregressive manner.

---

## ✨ Features

- Built a Transformer Encoder model from scratch using PyTorch.
- Trained on the DailyDialog conversational dataset.
- Implemented sinusoidal positional encoding to preserve word order.
- Used multi-head self-attention to capture contextual relationships between words.
- Applied causal masking for autoregressive next-word prediction.
- Used dynamic padding with a custom DataLoader for efficient batch processing.
- Trained using CrossEntropy Loss and the AdamW optimizer.
- Implemented Top-k sampling with temperature-based decoding for more natural text generation.
- Saved the trained model and vocabulary for inference.

---

## 🧠 Model Architecture

The model follows a Transformer Encoder architecture for next-word prediction.

```
Input Sentence
      │
      ▼
 Tokenization
      │
      ▼
Word Embeddings
      │
      ▼
Positional Encoding
      │
      ▼
Transformer Encoder
(Multi-Head Self-Attention + Feed Forward Network)
      │
      ▼
Linear Layer
      │
      ▼
Softmax
      │
      ▼
Predicted Next Word
```

The model generates text autoregressively by predicting one word at a time and feeding each predicted word back into the model to generate the next token.

---

## 📊 Dataset

This project is trained on the **DailyDialog** dataset, a high-quality multi-turn conversational dataset containing dialogues from everyday life.

**Dataset Details**

- **Dataset:** DailyDialog
- **Domain:** Daily Human Conversations
- **Language:** English
- **Training Samples:** 100,000+ utterances
- **Task:** Next-word prediction

The dataset was preprocessed by building a custom vocabulary, converting text into numerical token sequences, and generating training samples for autoregressive next-word prediction.

---

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|--------|
| Framework | PyTorch |
| Embedding Dimension | 128 |
| Transformer Encoder Layers | 2 |
| Attention Heads | 4 |
| Feed Forward Dimension | 512 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |
| Batch Size | 64 |
| Epochs | 20 |

---

## 📈 Training Results

The model showed steady convergence during training.

| Metric | Value |
|---------|--------|
| Training Epochs | 20 |
| Final Average Training Loss | **2.74** |

The trained model successfully learned conversational language patterns and generated context-aware next-word predictions using autoregressive decoding.

---

## 💬 Sample Predictions

Example 1

```
Input:
how are

Generated:
how are you doing?
```

Example 2

```
Input:
I am

Generated:
I am sure you know what to do.
```

> *Outputs vary because Top-k sampling with temperature introduces controlled randomness during text generation.*

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/<your-github-username>/Next-Word-Prediction-Using-Transformer.git
```

### 2. Navigate to the project directory

```bash
cd Next-Word-Prediction-Using-Transformer
```

### 3. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the notebook

Launch Jupyter Notebook or Google Colab and open:

```
notebooks/next_word_predictor.ipynb
```

Train the model or load the saved model from the `models` directory for inference.

---

## 📂 Project Structure

```
Next-Word-Prediction-Using-Transformer/
│
├── notebooks/
│   └── next_word_predictor.ipynb
│
├── models/
│   ├── Next_word_predictor.pth
│   └── vocab.pkl
│
├── images/
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 🔮 Future Improvements

- Train on larger conversational datasets.
- Implement a Decoder-only Transformer (GPT-style) architecture.
- Add Beam Search and Top-p (Nucleus) Sampling.
- Evaluate the model using metrics such as Perplexity and BLEU.
- Deploy the model as a web application using Streamlit or Gradio.

---

## 👨‍💻 Author

**Radhey Shyam Sharma**


If you found this project useful, feel free to ⭐ the repository.