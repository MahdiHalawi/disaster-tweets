# 🚨 Disaster Tweet Classifier — BERT

Classifies tweets as real disasters or not using a
fine-tuned BERT model. Built as part of the Kaggle
"NLP with Disaster Tweets" competition.

## 🎯 Results

| Metric | Score |
|--------|-------|
| Validation Accuracy | 83.19% |
| Kaggle F1 Score | 0.83 |

## 🔍 Project Overview

This project fine-tunes Google's pretrained BERT model
on 7,613 tweets to classify whether a tweet describes
a real disaster or not.

Key findings from EDA:
- Real disaster tweets are longer on average (108 chars)
  vs non-disaster tweets (95 chars)
- Dataset is fairly balanced (43% disaster, 57% not)

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| BERT (bert-base-uncased) | Pretrained language model |
| Hugging Face Transformers | Model loading and tokenization |
| PyTorch | Training framework |
| Google Colab (T4 GPU) | Training environment |
| Kaggle | Competition platform |

## 🚀 How to Run

### Install dependencies
pip install -r requirements.txt

### Train the model
python bert_model.py

## 🧠 What I Learned

- How Transformers and attention mechanism work
- Fine-tuning pretrained BERT for classification
- PyTorch Dataset and DataLoader
- Transfer learning in practice
- Why context matters more than word frequency

## 👤 Author
**Mahdi Halawi**
- [LinkedIn](https://www.linkedin.com/in/mahdi-halawi-31a8693a9/)
- [GitHub](https://github.com/MahdiHalawi)