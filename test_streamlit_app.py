"""Tests for the Streamlit interface (main.py).

Run from the project folder:
    python -m unittest -v test_streamlit_app.py

Streamlit's AppTest runs main.py like a browser session would, but without a browser.
The first test class starts a real Spark session, so the whole file takes about a minute.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

import inverted_index
import positional_index
import ranking
import term_matrix

PROJECT_FOLDER = Path(__file__).resolve().parent
MAIN_FILE = str(PROJECT_FOLDER / "main.py")
HEALTHCARE = str(PROJECT_FOLDER / "dataset" / "1. Healthcare")


def new_app():
    """Open the Streamlit page (this starts Spark the first time)."""
    st.cache_resource.clear()
    return AppTest.from_file(MAIN_FILE, default_timeout=300).run()


def click(app, label):
    """Click the button with this label and run the page again."""
    button = [b for b in list(app.button) + list(app.sidebar.button) if b.label == label][0]
    button.click()
    app.run()


def import_folder(app, folder):
    """Type a folder path and click Import Dataset."""
    app.text_input(key="folder_input").set_value(folder)
    click(app, "Import Dataset")


def search(app, model, query):
    """Choose a model, type a query, click Search and return the stored result."""
    app.sidebar.radio(key="model_choice").set_value(model).run()
    app.text_input(key="query_input").set_value(query)
    click(app, "Search")
    return app.session_state["search"]


def ids_of(result):
    return sorted(result["document_ids"])


class StreamlitAppTests(unittest.TestCase):
    def test_healthcare_expected_results(self):
        """The four queries of HEALTHCARE_EXPECTED_SEARCH_RESULTS.txt."""
        app = new_app()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([s.value for s in app.success], ["Spark status: ready (local mode)."])
        import_folder(app, HEALTHCARE)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([s.value for s in app.sidebar.success], ["Dataset imported. All three models were built."])
        self.assertEqual([m.value for m in app.sidebar.metric], ["10"])
        positional = "Positional Index"
        self.assertEqual(ids_of(search(app, positional, "patient care")), ["d1", "d5", "d6"])
        self.assertEqual(ids_of(search(app, positional, "medical research")), ["d3", "d5", "d8"])
        self.assertEqual(ids_of(search(app, positional, "patient care AND medical research")), ["d5"])
        self.assertEqual(ids_of(search(app, positional, "patient care AND NOT medical research")), ["d1", "d6"])
        # The phrase "patient care" starts at positions 1 and 7 in d5.
        full_index = app.session_state["dataset"]["cache"]["full index Positional Index"][1]
        row = full_index[(full_index["Term"] == "patient") & (full_index["Document ID"] == "d5")]
        self.assertIn("1", row.iloc[0]["Positions"])

    def test_all_three_models_and_ranking_details(self):
        app = new_app()
        import_folder(app, HEALTHCARE)
        for model in ("Positional Index", "Inverted Index", "Term-Document Matrix"):
            result = search(app, model, "patient AND care")
            self.assertEqual(ids_of(result), ["d1", "d5", "d6", "d9"])
            self.assertEqual(result["document_ids"], result["ranking"]["ranked_ids"])
        # The Ranking Details expander shows every ranking table.
        self.assertEqual(len(app.expander), 1)
        self.assertEqual(len(app.expander[0].dataframe), len(result["ranking"]["tables"]))
        # Six Collection Tables are built from the same dataset.
        self.assertEqual(len(app.session_state["dataset"]["cache"]["collection tables"]), 6)

    def test_nothing_is_rebuilt_after_the_import(self):
        calls = {}

        def count(module, name):
            original = getattr(module, name)

            def wrapper(*arguments, **keywords):
                calls[name] = calls.get(name, 0) + 1
                return original(*arguments, **keywords)

            setattr(module, name, wrapper)
            self.addCleanup(setattr, module, name, original)

        count(positional_index, "build_positional_index")
        count(inverted_index, "build_inverted_index")
        count(term_matrix, "build_term_matrix")
        count(ranking, "build_ranking_data")
        count(ranking, "build_collection_tables")
        app = new_app()
        import_folder(app, HEALTHCARE)
        after_import = dict(calls)
        self.assertEqual(sorted(after_import.values()), [1, 1, 1, 1, 1])
        for model in ("Inverted Index", "Term-Document Matrix", "Positional Index"):
            search(app, model, "patient")
            app.selectbox(key="all_documents_choice").select("d3").run()
        self.assertEqual(calls, after_import)

    def test_import_errors_are_shown_and_do_not_crash(self):
        app = new_app()
        import_folder(app, "")
        self.assertEqual([e.value for e in app.sidebar.error], ["Please type or choose a dataset folder first."])
        import_folder(app, "/this/folder/does/not/exist")
        self.assertEqual([e.value for e in app.sidebar.error], ["The selected path is not a valid folder."])
        with tempfile.TemporaryDirectory() as empty_folder:
            import_folder(app, empty_folder)
            self.assertEqual([e.value for e in app.sidebar.error], ["The selected folder is empty."])
            Path(empty_folder, "notes.md").write_text("not a txt file")
            import_folder(app, empty_folder)
            self.assertEqual([e.value for e in app.sidebar.error], ["No TXT files were found in the selected folder."])
        self.assertEqual(len(app.exception), 0)
        self.assertIsNone(app.session_state["dataset"])

    def test_failed_import_keeps_the_previous_dataset(self):
        app = new_app()
        import_folder(app, HEALTHCARE)
        original = inverted_index.build_inverted_index

        def broken(spark, documents):
            raise RuntimeError("simulated Spark failure")

        inverted_index.build_inverted_index = broken
        self.addCleanup(setattr, inverted_index, "build_inverted_index", original)
        import_folder(app, str(PROJECT_FOLDER / "dataset" / "2. Technology"))
        errors = [e.value for e in app.sidebar.error]
        self.assertIn("simulated Spark failure", errors[0])
        self.assertIn("The models could not be built", errors[0])
        self.assertTrue(app.session_state["dataset"]["folder_path"].endswith("1. Healthcare"))
        self.assertEqual(ids_of(search(app, "Positional Index", "patient care")), ["d1", "d5", "d6"])
        # After the problem is gone, the import works again.
        inverted_index.build_inverted_index = original
        import_folder(app, str(PROJECT_FOLDER / "dataset" / "2. Technology"))
        self.assertTrue(app.session_state["dataset"]["folder_path"].endswith("2. Technology"))

    def test_stop_spark_then_search_then_import_again(self):
        app = new_app()
        import_folder(app, HEALTHCARE)
        click(app, "Stop Spark")
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.warning[0].value.startswith("Spark status: stopped."))
        # Searching is plain Python, so it still works while Spark is stopped.
        self.assertEqual(ids_of(search(app, "Positional Index", "patient care")), ["d1", "d5", "d6"])
        # Importing starts a new Spark session.
        import_folder(app, str(PROJECT_FOLDER / "dataset" / "3. Education"))
        self.assertIn("Spark status: ready (local mode).", [s.value for s in app.success])
        self.assertTrue(app.session_state["dataset"]["folder_path"].endswith("3. Education"))

    def test_other_datasets_without_hardcoded_names_or_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "zeta.txt").write_text("Red apples are sweet and sweet apples", encoding="utf-8")
            Path(folder, "alpha10.txt").write_text("Green tea and red tea is sweet", encoding="utf-8")
            Path(folder, "alpha2.txt").write_text("apples and tea", encoding="utf-8")
            app = new_app()
            import_folder(app, folder)
            self.assertEqual(len(app.exception), 0)
            documents = app.session_state["dataset"]["documents"]
            # Natural order (alpha2 before alpha10), the same rule as the Tkinter version.
            self.assertEqual([d[0] for d in documents], ["alpha2", "alpha10", "zeta"])
            self.assertEqual([m.value for m in app.sidebar.metric], ["3"])
            self.assertEqual(ids_of(search(app, "Inverted Index", "red AND sweet")), ["alpha10", "zeta"])
            self.assertEqual(ids_of(search(app, "Term-Document Matrix", "apples OR tea")), ["alpha10", "alpha2", "zeta"])
            self.assertEqual(ids_of(search(app, "Positional Index", "red apples")), ["zeta"])

    def test_browse_button_puts_the_chosen_folder_in_the_text_box(self):
        class Answer:
            returncode = 0
            stdout = "/some/chosen/folder\n"

        original = subprocess.run
        subprocess.run = lambda *arguments, **keywords: Answer()
        self.addCleanup(setattr, subprocess, "run", original)
        app = new_app()
        click(app, "Browse...")
        self.assertEqual(app.text_input(key="folder_input").value, "/some/chosen/folder")


class SparkFailureTest(unittest.TestCase):
    def test_clear_error_when_java_is_missing(self):
        """Run a separate Python process in which Java cannot be found."""
        script = textwrap.dedent(
            f"""
            import os, sys
            os.environ["JAVA_HOME"] = "/nonexistent"
            os.environ["PATH"] = "/nonexistent"
            sys.path.insert(0, {str(PROJECT_FOLDER)!r})
            from streamlit.testing.v1 import AppTest
            app = AppTest.from_file({MAIN_FILE!r}, default_timeout=120).run()
            print("EXCEPTIONS", len(app.exception))
            print("ERROR", app.error[0].value.replace("\\n", " ")[:120])
            print("TRYAGAIN", [b.label for b in app.button if b.label == "Try again"])
            app.text_input(key="folder_input").set_value({HEALTHCARE!r})
            [b for b in app.sidebar.button if b.label == "Import Dataset"][0].click()
            app.run()
            print("IMPORT", app.sidebar.error[0].value.replace("\\n", " ")[:80])
            print("DATASET", app.session_state["dataset"])
            """
        )
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=str(PROJECT_FOLDER), timeout=300)
        lines = {line.split(" ", 1)[0]: line.split(" ", 1)[1] for line in done.stdout.splitlines() if " " in line}
        self.assertEqual(lines["EXCEPTIONS"], "0", done.stderr[-500:])
        self.assertIn("Spark could not start. Please check that Java is installed.", lines["ERROR"])
        self.assertIn("Try again", lines["TRYAGAIN"])
        self.assertIn("Spark could not start", lines["IMPORT"])
        self.assertEqual(lines["DATASET"], "None")


if __name__ == "__main__":
    unittest.main()
