# 🧠 GPT From Scratch – Decoder-Only Architecture

A fully functional **decoder-only GPT model** built from scratch using **TensorFlow/Keras**, implementing core transformer components such as **multi-head self-attention**, **positional encoding**, and **feed-forward layers**.  
This project demonstrates the foundation of modern LLMs like GPT-2 and GPT-3 in a simple, educational form.

---

## 🚀 Project Overview

This project implements a **GPT-style language model** that learns to generate text token-by-token using an autoregressive approach.  
It’s trained on a custom text dataset (`data.txt`) and can be used to generate coherent sequences from a given prompt.

### 🧩 Key Features
- ✅ Decoder-only transformer architecture (no encoder)
- ✅ Custom **Positional Encoding** implementation
- ✅ **Multi-Head Self-Attention** with residual connections
- ✅ **Feed-Forward Neural Network (FFN)** blocks
- ✅ **Causal masking** (optional) for autoregressive training
- ✅ Tokenizer saved & reused for text generation
- ✅ Text generation with **temperature sampling**

---

## 🏗️ Architecture

```
Input → Embedding → Positional Encoding → [Transformer Blocks × N] → Dense(vocab_size)
```

Each transformer block contains:
1. Multi-Head Self-Attention  
2. Add & LayerNorm  
3. Feed Forward Network  
4. Add & LayerNorm  

---

## 🧮 Model Parameters

| Parameter         | Value |
|--------------------|-------|
| Vocabulary Size    | 5000  |
| Max Sequence Length| 100   |
| Embedding Dim      | 256   |
| Num of Heads       | 8     |
| FFN Dim            | 1024  |
| Num of Layers      | 4     |
| Batch Size         | 32    |
| Epochs             | 10    |

---

## 📂 Project Structure

```
📁 GPT_from_Scratch/
│
├── data.txt                        # Training text data
├── gpt_from_scratch_decoder_only_architechture.py   # Main training script
├── tokenizer.pkl                    # Saved tokenizer
├── gpt_from_scratch_decoder_only_architechture.keras # Saved trained model
├── README.md                        # Project documentation
└── requirements.txt                  # Required Python libraries
```

---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/gpt_from_scratch_decoder_only_architechture.git
cd gpt_from_scratch_decoder_only_architechture
```

### 2️⃣ Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate       # For Linux/Mac
venv\Scripts\activate        # For Windows
```

### 3️⃣ Install Dependencies
```bash
pip install tensorflow numpy pickle5
```

---

## 🧠 Training the Model

```bash
python gpt_from_scratch_decoder_only_architechture.py
```

The model will:
- Tokenize the input text (`data.txt`)
- Train using next-token prediction
- Save the trained model (`.keras`) and tokenizer (`.pkl`)

---

## 📝 Text Generation

Once training is complete, you can generate text using your trained GPT model.

```python
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# Load model and tokenizer
model = tf.keras.models.load_model(
    "gpt_from_scratch_decoder_only_architechture.keras",
    custom_objects={"PositionalEncoding": PositionalEncoding}
)
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Text generation
seed_text = "who is Rohan Deshmukh"
generated = generate_text(seed_text, model, tokenizer, num_tokens=50, temperature=1.0)
print("📝 Generated Text:\n", generated)
```

---

## 🔥 Example Output

```
📝 Generated Text:
who is Rohan Deshmukh he is a student of artificial intelligence and machine learning who works on transformers and neural networks in gpt architecture
```

---

## 📊 Future Improvements
- [ ] Add **Causal Masking** for perfect decoder-only behavior  
- [ ] Implement **Top-k / Top-p sampling**  
- [ ] Add **Learning Rate Scheduler (Warmup)**  
- [ ] Fine-tune on larger datasets (WikiText, BooksCorpus)  
- [ ] Deploy as an interactive chatbot  

---

## 🧑‍💻 Author

**Mohammed Asif Ameen Baig**  
🎓 B.Tech in Robotics & Automation Engineering – GNA University   
📧 [mohammedasifameenbaig684@gmail.com](mailto:mohammedasifameenbaig684@gmail.com)  
🌐 GitHub: [asif684](https://github.com/asif684)

---

## 🧾 License

This project is released under the **MIT License** – free to use and modify for learning and research purposes.

---

⭐ **If you like this project, don’t forget to star the repository!**

