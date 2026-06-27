# Project 72: Semantic Search with Sentence Embeddings

This repository implements a **Semantic Search Engine** using a pre-trained **Sentence Transformer** model (`sentence-transformers/all-MiniLM-L6-v2`) on a **TensorFlow** backend. The system indexes a document corpus and finds the most relevant document for a given search query by calculating the cosine similarity of their dense vector representation.

Unlike traditional keyword-based search (e.g., TF-IDF or BM25) which requires exact token matches, semantic search retrieves documents based on their underlying meaning. For example, a query about *"Japan's capital"* correctly matches a document about *Tokyo*, and a query about a *"soccer championship"* matches the *FIFA World Cup*, even if there are no shared words between the query and target document.

---

## Mathematical Formulation

1. **Embedding Extraction**:
   For any text segment (document $D_j$ or query $Q$), the transformer extracts token-level hidden state vectors:
   $$H \in \mathbb{R}^{B \times T \times D}$$
   where $B$ is batch size, $T$ is token sequence length, and $D$ is the embedding dimension ($384$ for MiniLM).

2. **Attention-Masked Mean Pooling**:
   To convert token-level matrices to a single sentence-level representation, we average the hidden state vectors across the sequence length, filtering out padding tokens using the attention mask $M \in \{0, 1\}^{B \times T}$:
   $$\mathbf{v} = \frac{\sum_{t=1}^{T} H_t \cdot M_t}{\sum_{t=1}^{T} M_t}$$

3. **L2 Normalization**:
   We scale each vector to unit length ($\|\mathbf{v}\|_2 = 1$):
   $$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$

4. **Cosine Similarity Retrieval**:
   Since the query vector $\hat{\mathbf{v}}_Q$ and document vectors $\hat{\mathbf{v}}_{D_j}$ are L2-normalized, the cosine similarity between the query and document is equal to their simple dot product:
   $$\text{Similarity}(Q, D_j) = \cos(\theta) = \hat{\mathbf{v}}_Q \cdot \hat{\mathbf{v}}_{D_j}$$
   The corpus index is ranked by sorting document similarities in descending order:
   $$\text{Rank}(Q) = \text{argsort}_{j} \left( \hat{\mathbf{v}}_Q \cdot \hat{\mathbf{v}}_{D_j} \right) [::-1]$$

---

## Document Corpus and Evaluated Queries

The engine indexes 8 diverse documents spanning distinct domains:
- **D0 (Space & NASA)**: Apollo lunar landing history.
- **D1 (Sourdough Baking)**: Steps to bake sourdough bread.
- **D2 (Deep Learning)**: Artificial neural networks modeling complex datasets.
- **D3 (Finance & Rates)**: Central bank rates, inflation, and economic stability.
- **D4 (World Cup Football)**: Global FIFA football competition.
- **D5 (Tokyo Travel)**: Visiting Asakusa Temple and Shibuya in Tokyo.
- **D6 (Python Decorators)**: Using decorators to modify function behavior.
- **D7 (Aerobic Exercise)**: Aerobic workouts boosting cardiovascular health.

We evaluate the search engine on 9 search queries, including semantic rephrasings (e.g. synonym replacements, semantic inferences) and one out-of-domain (negative) query:
1. *"How can I make sourdough bread at home?"* (Expected: D1)
2. *"What is the history of NASA's lunar landings?"* (Expected: D0)
3. *"Methods for training deep neural networks."* (Expected: D2)
4. *"Best places to visit in Japan's capital."* (Expected: D5 - Tokyo Travel)
5. *"How to change a function's behavior in Python?"* (Expected: D6 - Python Decorators)
6. *"The influence of federal bank rates on the economy."* (Expected: D3 - Finance & Rates)
7. *"What is the global soccer championship?"* (Expected: D4 - World Cup Football)
8. *"Tips for improving heart health and physical endurance."* (Expected: D7 - Aerobic Exercise)
9. *"Quantum mechanics describes the behavior of subatomic particles."* (Negative Query - Expected low similarity scores across all documents)

---

## Getting Started

### Prerequisites

Install the necessary libraries:
```bash
pip install tensorflow transformers matplotlib numpy
```

### Running the Search Engine

To build the index, evaluate search queries, compute latencies, and output the visual dashboard, execute:
```bash
python main.py
```

---

## Results & Visual Dashboard

Upon execution, the script generates a performance dashboard saved as `search_results.png`.

![Semantic Search Dashboard](search_results.png)

The dashboard presents four visual panels:
1. **Single Query Retrieval Rankings (Query 4)**: A horizontal bar chart illustrating the retrieval scores for the query *"Best places to visit in Japan's capital."*, showing a strong matching peak for the target Tokyo Travel document (highlighted in emerald green).
2. **Query vs. Document Similarity Matrix**: A heatmap showing the similarity scores of all 9 test queries against the 8 documents. A prominent diagonal shows high match confidence for queries 1-8, while the negative query (Q9) shows low score coefficients across all documents.
3. **2D Projection of Semantic Space**: PCA (computed via SVD) mapping document and query embeddings in 2D space. Line connections visually link query queries to their target document clusters, proving semantic mapping proximity.
4. **Engine Performance & System Metrics**: KPI panel showing system configuration, corpus capacity, average search latency (in milliseconds), and semantic margin scores.
