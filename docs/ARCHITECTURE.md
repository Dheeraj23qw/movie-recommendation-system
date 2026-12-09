# 📐 Technical Architecture & System Specification: Content-Based Movie Recommendation Engine

> **System Design, Mathematical Foundations, Vector Space Retrieval, Cosine Geometry, and Architectural Tradeoffs for Catalog Discovery.**

---

## 📑 Table of Contents
1. [System Overview & Recommender Taxonomy](#1-system-overview--recommender-taxonomy)
2. [NLP Pipeline & Metadata Soup Engineering](#2-nlp-pipeline--metadata-soup-engineering)
3. [Mathematical Foundations of Vector Space Retrieval](#3-mathematical-foundations-of-vector-space-retrieval)
   - [Sublinear Term Frequency (TF)](#sublinear-term-frequency-tf)
   - [Smooth Inverse Document Frequency (IDF)](#smooth-inverse-document-frequency-idf)
   - [L2 Normalization & Cosine Geometry](#l2-normalization--cosine-similarity-geometry)
4. [Scalability Architecture: From $O(N^2)$ to Approximate Nearest Neighbors](#4-scalability-architecture)
5. [Engineering Decisions & Architectural Tradeoffs](#5-engineering-decisions--architectural-tradeoffs)

---

## 1. System Overview & Recommender Taxonomy

### Problem Statement
In media catalogs and streaming platforms, users seek personalized discovery based on thematic, stylistic, and directorial attributes. 
Recommender systems generally adopt three paradigms:
* **Collaborative Filtering (CF)**: Learns from user interaction matrices. High discovery breadth, but fundamentally crippled by the **Cold-Start Problem** (inability to recommend newly ingested items with zero interactions).
* **Content-Based Filtering (CBF)**: Operates purely on intrinsic item metadata. Provides instantaneous zero-cold-start recommendations and fully transparent explainability.
* **Hybrid Systems**: Blends CBF item vectors with CF latent interaction factors.

Our architecture implements an NLP-driven Content-Based Recommendation Engine capable of sub-5 millisecond similarity scoring across an enriched corpus of 110+ curated films.

---

## 2. NLP Pipeline & Metadata Soup Engineering

### The Metadata Soup Architecture
Unstructured plot summaries contain significant noise tokens (*"man"*, *"woman"*, *"city"*, *"life"*). High-salience metadata signals (directorial vision, core genre combinations, key actors) carry far higher thematic intent.

```mermaid
flowchart TD
    A[Raw Film Record] --> B[Genre Extraction x2]
    A --> C[Director Extraction x2]
    A --> D[Lead Cast Extraction x1]
    A --> E[Thematic Keywords x1]
    A --> F[Plot Overview x1]
    B & C & D & E & F --> G[Weighted Metadata Soup String]
    G --> H[Token Cleaning & Stop-Word Removal]
    H --> I[TF-IDF Vectorizer with Unigrams + Bigrams]
    I --> J[Normalized Item-Term Matrix]
```

### Mathematical Principle of Controlled Token Repetition
In standard Vector Space Models, field weighting can be achieved without modifying sparse vector libraries by repeating high-salience terms:
$$\text{Soup} = 2 \times \text{Genres} + 2 \times \text{Director} + \text{Cast} + \text{Keywords} + \text{Overview}$$
The raw term frequency $f_{t, d}$ for the director and genres is doubled:
$$f_{\text{Christopher Nolan}} = 2 \implies \text{TF}(\text{Christopher Nolan}) \uparrow$$
This directly scales the component magnitude of the director in the resulting sparse vector, ensuring that films sharing the same director or genre naturally achieve higher dot-product projections.

---

## 3. Mathematical Foundations of Vector Space Retrieval

### Sublinear Term Frequency (TF)
To prevent long movie synopses from artificially dominating shorter ones, we apply sublinear scaling:
$$\text{TF}(t, d) = 1 + \log(f_{t, d}) \quad \text{for } f_{t, d} > 0 \quad (\text{else } 0)$$
Sublinear scaling models diminishing marginal relevance: a synopsis mentioning *"space"* 8 times is not 8 times more relevant than one mentioning it twice.

### Smooth Inverse Document Frequency (IDF)
IDF downweights ubiquitous words that appear across virtually all documents while elevating discriminative tokens:
$$\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + \text{DF}(t)}\right) + 1$$
Where:
* $|D|$ is the total number of indexed movies.
* $\text{DF}(t) = |\{d \in D : t \in d\}|$ is the document frequency of term $t$.
* Smooth IDF prevents division by zero for out-of-vocabulary terms and prevents non-discriminative terms from being zeroed out.

### $L_2$ Normalization & Cosine Similarity Geometry

#### 1. Unit Sphere Normalization
Each raw TF-IDF vector $\mathbf{v}_d$ is projected onto the unit hypersphere:
$$\mathbf{u}_d = \frac{\mathbf{v}_d}{\|\mathbf{v}_d\|_2} = \frac{\mathbf{v}_d}{\sqrt{\sum_{k=1}^V v_{d, k}^2}}$$

#### 2. Cosine Similarity Formula
The cosine similarity between query movie $\mathbf{u}$ and candidate movie $\mathbf{v}$ is the cosine of angle $\theta$ between their unit vectors:
$$\text{Similarity}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \sum_{k=1}^V u_k v_k$$
Because vectors are $L_2$-normalized, pairwise cosine similarity simplifies to an **inner dot product**:
$$\mathbf{S} = \mathbf{U} \mathbf{U}^T$$
Where $\mathbf{U} \in \mathbb{R}^{N \times V}$ is the normalized document-term matrix.

#### 3. Length Invariance: Cosine vs. Euclidean Distance
Euclidean distance is sensitive to document length:
$$\|\mathbf{u} - \mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + \|\mathbf{v}\|_2^2 - 2(\mathbf{u} \cdot \mathbf{v}) = 2(1 - \cos(\theta))$$
Because $2(1 - \cos(\theta))$ is strictly monotonic, maximizing cosine similarity is mathematically identical to minimizing Euclidean distance on the unit sphere. A 50-word synopsis and a 500-word synopsis sharing identical thematic keywords will share angle $\theta \approx 0 \implies \cos(\theta) \approx 1.0$, whereas Euclidean distance would penalize their differing lengths.

---

## 4. Scalability Architecture

### Computational & Memory Profile
* **Pairwise Matrix Construction**: For $N$ movies and vocabulary size $V$, computing $\mathbf{U} \mathbf{U}^T$ requires $O(N^2 V)$ floating-point operations.
* **Storage Footprint**: A dense float32 matrix for $N$ movies requires $N^2 \times 4$ bytes:
  * For $N = 1,000$: $4\text{ MB}$ (instantaneous in RAM).
  * For $N = 100,000$: $40\text{ GB}$ (exceeds single-node memory).

### Enterprise Scaling: Approximate Nearest Neighbors (ANN)
For catalogs scaling beyond $10^5$ items:
1. **Dense Vector Embeddings**: Generate 384-d or 768-d semantic embeddings via sentence transformers (`all-MiniLM-L6-v2`).
2. **ANN Indexing (FAISS / HNSW)**:
   * Construct a Hierarchical Navigable Small World (HNSW) graph index.
   * Query latency drops from exhaustive $O(N)$ linear scans to logarithmic **$O(\log N)$**.
   * Employs vector quantization (Product Quantization - PQ) to reduce RAM consumption by up to $85\%$.

---

## 5. Engineering Decisions & Architectural Tradeoffs

### Decision 1: TF-IDF vs. Dense Transformer Embeddings
* **Context**: Choosing vector representation methodology for catalog discovery.
* **Rationale**: Sparse TF-IDF provides deterministic keyword matching, zero GPU inference overhead, sub-millisecond similarity computation, and complete transparency. The exact matching tokens (e.g. director names, specific subgenres) can be directly inspected, making it the ideal engine for attribute-driven catalog navigation.

### Decision 2: Bigram Inclusion (`ngram_range=(1, 2)`)
* **Context**: Capturing multi-word semantic concepts.
* **Rationale**: Unigrams treat words in isolation, losing vital context (e.g., 'science' and 'fiction' as separate tokens match general fiction and science textbooks). The bigram 'science fiction' captures the specific genre entity. Bigrams also preserve key movie tropes like 'time travel', 'black hole', and 'cold war'.

### Decision 3: Substring Search with `regex=False`
* **Context**: Supporting arbitrary user search queries in `recommender.py`.
* **Rationale**: `pandas.Series.str.contains()` defaults to `regex=True`. User queries containing parentheses (e.g., `Dune: Part Two (2024)`) or brackets trigger regex syntax compilation errors (`re.error: missing )`). Passing `regex=False` guarantees safe literal substring matching.

### Decision 4: Explicit Misses Instead of Silent Fallbacks
* **Context**: Handling unknown or ambiguous movie queries.
* **Rationale**: Returning top-rated titles for an unknown query looked like a recommendation but was not one. The engine now resolves an exact title first, then a unique substring; otherwise it raises `MovieNotFoundError` with "did you mean" suggestions (substring matches or `difflib` close matches), which the API returns as `404`.

### Decision 5: Production Latency Budget
* **Context**: Maintaining responsive autocomplete and recommendation rendering.
* **Rationale**: The sparse, L2-normalised TF-IDF matrix is saved as `tfidf_matrix.npz` and the catalog as `catalog.csv`. A request multiplies the matrix by one row (cosine similarity, O(N)), which stays fast without the dense N × N matrix that grows quadratically with the catalog.
