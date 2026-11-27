"""Regression tests for the Healthcare Information Retrieval project.

Run from the project folder:
    python -m unittest -v test_ir_system.py
"""

import math
import os
import unittest
from pathlib import Path

from pyspark.sql import SparkSession

import boolean_query
from inverted_index import build_inverted_index, search_inverted_boolean
from positional_index import (
    build_positional_index,
    search_positional_boolean,
    search_positional_phrase,
)
from ranking import (
    build_ranking_data,
    calculate_ranking,
    calculate_weighted_tf,
    get_scoring_words,
)
from term_matrix import build_term_matrix, search_term_matrix_boolean


PROJECT_FOLDER = Path(__file__).resolve().parent
DATASET_FOLDER = PROJECT_FOLDER / "dataset"


def load_healthcare_documents():
    """Read the ten Healthcare text files in natural document order."""
    documents = []

    for number in range(1, 11):
        file_path = DATASET_FOLDER / f"d{number}.txt"
        text = file_path.read_text(encoding="utf-8").strip()
        documents.append((f"d{number}", text))

    return documents


class HealthcareProjectTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("PYSPARK_PYTHON", os.sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", os.sys.executable)

        cls.spark = (
            SparkSession.builder
            .master("local[2]")
            .appName("HealthcareIRTests")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

        cls.documents = load_healthcare_documents()
        cls.positional_model = build_positional_index(cls.spark, cls.documents)
        cls.inverted_model = build_inverted_index(cls.spark, cls.documents)
        cls.matrix_model = build_term_matrix(cls.spark, cls.documents)
        cls.ranking_data = build_ranking_data(cls.spark, cls.positional_model)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "spark"):
            cls.spark.stop()

    def test_dataset_has_ten_documents(self):
        self.assertEqual(len(self.documents), 10)
        self.assertEqual(
            self.positional_model["document_ids"],
            [f"d{number}" for number in range(1, 11)],
        )

    def test_positional_index_uses_one_based_positions(self):
        index = self.positional_model["index"]
        self.assertEqual(index["patient"]["d5"], [1, 3, 7])
        self.assertEqual(index["care"]["d5"], [2, 8])

    def test_patient_care_phrase_matches_expected_documents(self):
        columns, rows, missing = search_positional_phrase(
            self.positional_model, ["patient", "care"]
        )
        self.assertEqual(missing, [])
        self.assertEqual([row[0] for row in rows], ["d1", "d5", "d6"])
        row_d5 = next(row for row in rows if row[0] == "d5")
        self.assertEqual(row_d5[1], "1, 7")
        self.assertEqual(row_d5[2], "1-2, 7-8")

    def test_medical_research_phrase_matches_expected_documents(self):
        _, rows, missing = search_positional_phrase(
            self.positional_model, ["medical", "research"]
        )
        self.assertEqual(missing, [])
        self.assertEqual([row[0] for row in rows], ["d3", "d5", "d8"])

    def test_healthcare_boolean_queries(self):
        both_phrases = search_positional_boolean(
            self.positional_model,
            "patient care AND medical research",
        )
        positive_without_negative = search_positional_boolean(
            self.positional_model,
            "patient care AND NOT medical research",
        )

        self.assertEqual(both_phrases["error"], "")
        self.assertEqual(both_phrases["matched_ids"], ["d5"])
        self.assertEqual(positive_without_negative["error"], "")
        self.assertEqual(positive_without_negative["matched_ids"], ["d1", "d6"])

    def test_other_models_build_and_evaluate_boolean_queries(self):
        inverted_result = search_inverted_boolean(
            self.inverted_model, "patient AND care AND medical AND research"
        )
        matrix_result = search_term_matrix_boolean(
            self.matrix_model, "patient AND care AND medical AND research"
        )

        self.assertEqual(inverted_result["error"], "")
        self.assertEqual(matrix_result["error"], "")
        self.assertEqual(inverted_result["matched_ids"], ["d5"])
        self.assertEqual(matrix_result["matched_ids"], ["d5"])

    def test_not_words_are_excluded_from_ranking_query_terms(self):
        positional_words = get_scoring_words(
            "patient care AND NOT medical research", True
        )
        term_words = get_scoring_words(
            "patient care AND NOT medical research", False
        )

        self.assertEqual(positional_words, ["patient", "care"])
        self.assertEqual(term_words, ["patient", "care", "research"])

    def test_ranking_statistics_and_weighted_tf(self):
        self.assertEqual(self.ranking_data["total_documents"], 10)
        self.assertEqual(self.ranking_data["document_frequency"]["patient"], 9)
        self.assertAlmostEqual(
            self.ranking_data["idf"]["patient"],
            math.log10(10 / 9),
            places=10,
        )
        self.assertAlmostEqual(calculate_weighted_tf(1), 1.0)
        self.assertAlmostEqual(calculate_weighted_tf(10), 2.0)
        self.assertEqual(calculate_weighted_tf(0), 0.0)

    def test_ranking_only_contains_returned_documents(self):
        query_words = get_scoring_words(
            "patient care AND NOT medical research", True
        )
        result = calculate_ranking(
            self.ranking_data,
            self.positional_model,
            query_words,
            ["d1", "d6"],
        )

        self.assertEqual(set(result["ranked_ids"]), {"d1", "d6"})
        self.assertEqual(set(result["similarity"]), {"d1", "d6"})
        self.assertGreaterEqual(
            result["similarity"][result["ranked_ids"][0]],
            result["similarity"][result["ranked_ids"][1]],
        )
        self.assertEqual(result["tables"][-1][0].split(" (")[0], "Final ranking")


if __name__ == "__main__":
    unittest.main()
