# Book Recommender

A semantic book recommender built with LLM embeddings. You describe the kind of book you want in plain language ("a book to teach children about nature") and it returns books whose descriptions are closest in meaning, instead of matching on keywords.

## Goal

Keyword search and "people who bought X also bought Y" systems only work when you already know what you're looking for, or when there's a lot of user data. The goal of this project is to recommend books from **what they're about**, using only their descriptions:

1. **Semantic search**: find books whose description matches a free-text query.
2. **Categories**: label every book as Fiction / Nonfiction (and children's variants) so results can be filtered.
3. **Emotional tone**: score each description for emotions (joy, sadness, fear, anger, surprise, disgust, neutral) so results can be sorted by mood, e.g. "something suspenseful" or "something uplifting".

## How it works

The project is split into notebooks, one per stage of the pipeline:

| Notebook | What it does |
| --- | --- |
| `data-exploration.ipynb` | Downloads the [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) dataset from Kaggle, analyses missing values (heatmap + Spearman correlation to check whether missing descriptions are biased toward certain books), and keeps books with a description of at least 25 words. Output: `books_cleaned.csv` (5,197 books). |
| `vector-search.ipynb` | Turns each description into an OpenAI embedding, stores them in a Chroma vector database, and retrieves the closest books to a query. Each description is prefixed with its ISBN so results can be mapped back to the full book record. |
| `text-classification.ipynb` | Maps the ~480 raw Google Books categories down to a few simple ones, then uses zero-shot classification (`facebook/bart-large-mnli`) to fill in the 1,454 books with no usable category. Output: `books_with_categories.csv`. |
| `sentiment-analysis.ipynb` | Runs a DistilRoBERTa emotion classifier on each sentence of a description and keeps the maximum score per emotion for the book. *(in progress)* |

## Stack

- **Python** with **Jupyter** notebooks (developed in PyCharm)
- **pandas / NumPy**: data cleaning and manipulation
- **seaborn / matplotlib**: exploratory analysis
- **kagglehub**: dataset download
- **LangChain** (`langchain-community`, `langchain-text-splitters`, `langchain-openai`, `langchain-chroma`): document loading, splitting and embeddings
- **OpenAI Embeddings**: vector representations of descriptions
- **Chroma**: vector database for similarity search
- **Hugging Face Transformers + PyTorch**: zero-shot classification and emotion classification, run locally on Apple Silicon (`mps`)

## Results so far

- Cleaned the dataset from ~6,800 to **5,197** books with meaningful descriptions.
- Semantic search returns relevant books for natural-language queries.
- The zero-shot Fiction/Nonfiction classifier reached **77.8% accuracy** on a 600-book test set (300 known Fiction and 300 known Nonfiction), which was good enough to fill in the missing categories. Books with an explicit fiction genre (fantasy, sci-fi, romance, etc.) are then forced to Fiction to correct obvious mistakes.

## What I learned

- **Data cleaning drives the quality of everything downstream.** Very short descriptions ("A novel.") give useless embeddings, so picking a minimum length by actually reading samples at each length range mattered more than any model choice.
- **Check whether missing data is random before dropping it.** A correlation check showed whether books missing descriptions differ from the others (age, page count, rating) before removing them.
- **How vector search works in practice:** embeddings, chunking, storing in a vector DB, and keeping an ID (the ISBN) in the text so results can be joined back to the dataframe.
- **Zero-shot classification** lets you label data with no training set, and you should still measure accuracy on data where you know the answer before trusting it.
- **LLM outputs need sanity checks.** Some fantasy and sci-fi books were labelled Nonfiction, so I combined model predictions with rules from the metadata.
- **Small pandas bugs fail silently.** Writing `.isna` instead of `.isna()` inside `np.where` didn't raise an error but wiped out thousands of categories. I now check things like `isna().sum()` after each transformation.

## Roadmap

- [ ] Finish emotion scoring for every book
- [ ] Combine search, category filter and emotion sorting into one recommendation function
- [ ] Build an interactive dashboard (e.g. Gradio) with book covers
- [ ] Fill in `requirements.txt`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy seaborn matplotlib kagglehub python-dotenv \
    langchain-community langchain-text-splitters langchain-openai langchain-chroma \
    transformers torch tqdm jupyter
```

Create a `.env` file with your OpenAI key (it's git-ignored):

```
OPENAI_API_KEY=your-key-here
```

Then run the notebooks in order: `data-exploration` → `vector-search` → `text-classification` → `sentiment-analysis`.
