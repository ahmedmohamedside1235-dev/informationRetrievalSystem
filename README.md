# Information Retrieval System — Healthcare

## Project overview

This project is an Information Retrieval System implemented with Python, PySpark, and Tkinter. It imports a folder of text documents, builds three retrieval models, supports phrase and Boolean searching, and ranks matching documents using TF-IDF and cosine similarity.

The submitted Healthcare dataset contains ten documents: `d1.txt` through `d10.txt`.

## Features

- **Positional Index:** stores each term, the documents containing it, and its 1-based token positions.
- **Inverted Index:** stores the documents containing each term.
- **Term-Document Matrix:** stores binary term presence for each document.
- **Phrase searching:** checks whether query words occur consecutively and in the exact order.
- **Boolean searching:** supports `AND`, `OR`, `NOT`, parentheses, and the model's existing word-grouping behavior.
- **Ranking:** calculates TF-IDF weights and cosine similarity for documents returned by the selected retrieval model's query.
- **Ranking details:** displays query-term weights, DF/IDF, returned-document vector lengths, per-document scoring details, and the final ranking.

## Requirements

- Windows 10/11 (the GUI uses Tkinter).
- Python 3.11.x.
- Java JDK 8, 11, or 17. JDK 17 is a suitable choice for this PySpark version.
- Python package listed in `requirements.txt`.

Tkinter is included with the standard Windows Python installer. Make sure Java is installed and available through `JAVA_HOME` or the system `PATH`.

## Installation

Open PowerShell in the project folder and run:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use the Python executable directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the application

From the project folder:

```powershell
python main.py
```

In the application:

1. Choose **Import Dataset**.
2. Select the `dataset` folder that contains `d1.txt` through `d10.txt`.
3. Wait for the Spark models and ranking statistics to finish building.
4. Open the search screen.
5. Select the retrieval model and enter a term, phrase, or Boolean query.
6. Use **Ranking Details** to inspect the calculation tables for the returned documents.

## Healthcare phrase queries

The assigned phrase queries are:

- `patient care`
- `medical research`

The Boolean examples from the Healthcare requirements are:

- `patient care AND medical research`
- `patient care AND NOT medical research`

For the Positional Index, consecutive words are treated as a phrase group. In the Inverted Index and Term-Document Matrix, the existing model behavior treats words as individual terms. The implementation's current behavior is documented here rather than changed.

## Run the tests

Install the requirements first, then run:

```powershell
python -m unittest -v test_ir_system.py
```

The test suite builds the three models from the supplied Healthcare dataset. Spark startup requires a working Java installation.

## Submission evidence

Capture screenshots from the application running on the target Windows computer. Suggested evidence:

1. The imported Healthcare dataset showing ten documents.
2. The Positional Index for `patient` and `care`, including positions.
3. Phrase search results for `patient care`.
4. Phrase search results for `medical research`.
5. The Boolean result for `patient care AND medical research`.
6. The Boolean result for `patient care AND NOT medical research`.
7. Ranking Details showing query weights, DF/IDF, vector lengths, per-document calculations, and final ranking.

Save the screenshots in a folder named `screenshots` before final submission.

## Project files

- `main.py` — Tkinter application and user interface.
- `positional_index.py` — Spark Positional Index and phrase/Boolean search.
- `inverted_index.py` — Spark Inverted Index and Boolean search.
- `term_matrix.py` — Spark Term-Document Matrix and Boolean search.
- `boolean_query.py` — shared Boolean query parser and evaluator.
- `ranking.py` — TF-IDF and cosine-similarity calculations.
- `dataset/` — the ten Healthcare text documents.
- `test_ir_system.py` — automated regression tests.
