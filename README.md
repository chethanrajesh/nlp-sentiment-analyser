# 🎭 NLP Sentiment Analyser

A beginner-friendly **machine learning sentiment classifier** built with Python, NLTK, and Scikit-Learn. It trains on movie reviews and predicts whether a given sentence is **POSITIVE** or **NEGATIVE** — with a confidence score!

## ✨ Features

- 🧹 **Text Preprocessing** — lowercasing, punctuation removal, stopword filtering
- 📊 **TF-IDF Vectorization** with bigrams for richer feature extraction
- 🤖 **Logistic Regression** model for accurate binary classification
- 📈 **5-Fold Cross-Validation** for reliable accuracy measurement
- 🎯 **Confidence Score** — shows how sure the model is (e.g. `POSITIVE (94.3%)`)
- 💬 **Interactive CLI** — type any sentence and get instant sentiment feedback

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/chethanrajesh/nlp-sentiment-analyser.git
cd nlp-sentiment-analyser
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the analyser
```bash
python sentiment_analysis.py
```

## 💬 Example Interactions

```
>> This movie was absolutely fantastic!
  POSITIVE  (97.2%)  [###################]

>> Worst film I have ever seen.
  NEGATIVE  (94.8%)  [##################]

>> The story was okay but acting was terrible.
  NEGATIVE  (68.5%)  [#############]
```

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| NLTK | Stopword removal |
| pandas | Dataset management |
| scikit-learn | TF-IDF, Logistic Regression, Cross-Validation |

## 📁 Project Structure

```
nlp-sentiment-analyser/
├── sentiment_analysis.py  # Main script
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## 🧠 How It Works

```
User Input
    │
    ▼
Text Cleaning (lowercase → remove punctuation → remove stopwords)
    │
    ▼
TF-IDF Vectorization (unigrams + bigrams)
    │
    ▼
Logistic Regression Model
    │
    ▼
POSITIVE / NEGATIVE + Confidence Score
```

## 📊 Model Performance

- **Algorithm**: Logistic Regression
- **Features**: TF-IDF with bigrams (`ngram_range=(1,2)`)
- **Validation**: 5-Fold Cross-Validation
- **Dataset**: 30 labelled movie reviews (15 positive, 15 negative)

> 💡 Accuracy improves significantly with more training data!

## 👨‍💻 Author

**evola** — [@chethanrajesh](https://github.com/chethanrajesh)

---
*Built as an NLP beginner project to explore text classification with machine learning.*
