# Information Retrieval System — Project Specification

## 1. Project version

**Assigned domain:** Healthcare  
**Dataset:** ten text documents, `d1.txt` to `d10.txt`  
**Application:** Python, PySpark, and Tkinter

All teams implement the same project functions. The assigned domain, dataset, and phrase queries differ between teams.

## 2. Dataset and text processing

The Healthcare dataset is stored in the `dataset` folder. The application reads `.txt` files and preserves natural document order (`d1`, `d2`, ..., `d10`).

The indexing modules:
- convert text to lowercase;
- normalize whitespace;
- split text into tokens using whitespace;
- use 1-based positions for the Positional Index.

The supplied dataset text is the basis for the expected search results. Changing document text or tokenization can change the results.

## 3. Retrieval models

### 3.1 Positional Index

Built with PySpark. For each term, the model stores the document IDs containing the term and every position at which it occurs in each document.

Positions start at 1 and count every token from left to right.

### 3.2 Inverted Index

Built with PySpark. For each term, the model stores the document IDs in which the term appears.

### 3.3 Term-Document Matrix

Built with PySpark. Rows represent terms and columns represent documents. A cell is `1` when the term appears in the document and `0` otherwise.

## 4. Search functions

### 4.1 Phrase queries

The Positional Index supports exact phrase matching. A phrase matches only when its words occur consecutively and in the same order.

Assigned Healthcare phrase queries:
- `patient care`
- `medical research`

### 4.2 Boolean queries

The system supports Boolean operators `AND`, `OR`, and `NOT`, including parentheses. The parser applies its existing operator precedence and the retrieval model's existing word-grouping rules.

Assigned Healthcare Boolean queries:
- `patient care AND medical research`
- `patient care AND NOT medical research`

The Positional Index evaluates consecutive word groups as phrases. The Inverted Index and Term-Document Matrix evaluate individual terms. This specification records the existing implementation behavior and does not redefine it.

## 5. Ranking

The ranking module uses the Positional Index and collection statistics. It ranks only the documents returned by the selected query; it does not replace or change Boolean matching.

The implemented conventions are:
- `N` is the number of documents in the collection.
- Raw TF is the number of occurrences of a term in a document.
- DF is the number of documents containing the term.
- IDF uses base-10 logarithms: `log10(N / DF)`.
- Weighted TF is `1 + log10(TF)` when TF is greater than zero; otherwise it is zero.
- TF-IDF is weighted TF multiplied by IDF.
- Document and query vectors use L2 normalization.
- Cosine similarity is the dot product of the normalized vectors.
- Returned documents are sorted by descending similarity.
- Words under `NOT` are excluded from query scoring. The Boolean query still determines which documents are returned.
- Detailed per-document scoring tables are displayed for at most ten top-ranked documents; the final ranking table includes all returned documents.

## 6. Application interface

The Tkinter application provides:
- dataset folder import;
- Spark session and retrieval-model construction;
- selection of a retrieval model;
- search input and search results;
- a document list and document viewer;
- a Ranking Details window with calculation tables.

## 7. Verification and submission

The project submission should include:
- all Python source files;
- the Healthcare dataset;
- `requirements.txt`;
- `README.md`;
- this `PROJECT_SPEC.md`;
- automated test file;
- screenshots or program outputs demonstrating the required functions.

Recommended screenshots are listed in `README.md`.

## 8. Explanatory topics for the report

The written report should explain:

1. **Positional information and phrase queries:** positions make it possible to verify that phrase terms occur consecutively and in the correct order.
2. **DF and IDF:** DF counts how many documents contain a term; IDF decreases as DF increases.
3. **Repeated terms and TF:** repeated occurrences increase raw TF and therefore affect weighted TF.
4. **TF-IDF and normalization:** TF-IDF weights terms using within-document frequency and collection-wide rarity; L2 normalization scales vectors to unit length.
5. **Similarity and ranking:** cosine similarity measures the alignment of normalized query and document vectors; larger scores rank higher.
6. **AND versus AND NOT:** AND returns documents satisfying both positive conditions; AND NOT returns documents satisfying the positive condition while excluding documents satisfying the negated condition.
