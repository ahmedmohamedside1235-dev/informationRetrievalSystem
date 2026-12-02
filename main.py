
import os
import subprocess
import sys
import pandas as pd
import streamlit as st
from pyspark.sql import SparkSession
from positional_index import build_positional_index
from positional_index import search_positional_boolean
from inverted_index import build_inverted_index
from inverted_index import search_inverted_boolean
from term_matrix import build_term_matrix
from term_matrix import search_term_matrix_boolean
from ranking import build_ranking_data
from ranking import get_scoring_words
from ranking import calculate_ranking
from ranking import build_collection_tables

st.set_page_config(page_title="Information Retrieval System", layout="wide")

POSITIONAL_MODEL = "Positional Index"
INVERTED_MODEL = "Inverted Index"
MATRIX_MODEL = "Term-Document Matrix"

if "dataset" not in st.session_state:
    st.session_state["dataset"] = None

if "search" not in st.session_state:
    st.session_state["search"] = None

if "import_message" not in st.session_state:
    st.session_state["import_message"] = None

if "spark_stopped" not in st.session_state:
    st.session_state["spark_stopped"] = False

if "spark_error" not in st.session_state:
    st.session_state["spark_error"] = ""

if "browse_error" not in st.session_state:
    st.session_state["browse_error"] = ""



def create_spark_session():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    builder = SparkSession.builder
    builder = builder.master("local[*]")
    builder = builder.appName("InformationRetrievalSystem")
    builder = builder.config("spark.ui.enabled", "false")
    builder = builder.config("spark.sql.shuffle.partitions", "4")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


@st.cache_resource(show_spinner=False)
def get_spark_session():
    return create_spark_session()


def start_spark():
    try:
        with st.spinner("Starting Spark, please wait..."):
            spark = get_spark_session()
    
        return spark, ""

    except Exception as error:
        return None, str(error)


def get_natural_sort_key(file_name):
    name_without_extension = os.path.splitext(file_name)[0]
    lower_name = name_without_extension.lower()
    number_start = len(lower_name)
    while number_start > 0 and lower_name[number_start - 1].isdecimal():
        number_start = number_start - 1
    text_part = lower_name[:number_start]
    number_text = lower_name[number_start:]
    if number_text != "":
        number_part = int(number_text)
    else:
        number_part = -1
    return (text_part, number_part, file_name)


def read_documents(folder_path):
    documents = []
    try:
        all_names = os.listdir(folder_path)
    except Exception as error:
        return [], "The folder could not be opened: " + str(error)
    if len(all_names) == 0:
        return [], "The selected folder is empty."

    all_names.sort(key=get_natural_sort_key)

    for file_name in all_names:
    
        if file_name.lower().endswith(".txt"):
        
            full_path = os.path.join(folder_path, file_name)
        
            if os.path.isfile(full_path):
            
                try:
                
                    with open(full_path, "r", encoding="utf-8-sig") as text_file:
                    
                        document_text = text_file.read()
            
                except Exception as error:
                
                    return [], "Could not read the file " + file_name + ": " + str(error)
            
                document_id = os.path.splitext(file_name)[0]
            
                documents.append((document_id, document_text))

    if len(documents) == 0:
    
        return [], "No TXT files were found in the selected folder."

    return documents, ""


def order_results_by_rank(selected_model, documents, column_names, rows, ranked_ids):
    natural_ids = []
    for document in documents:
        natural_ids.append(document[0])
    ordered_ids = list(ranked_ids)
    for document_id in natural_ids:
        if document_id not in ranked_ids:
            ordered_ids.append(document_id)
    if selected_model == POSITIONAL_MODEL:
        new_rows = []
        for document_id in ranked_ids:
            for row in rows:
                if row[0] == document_id:
                    new_rows.append(row)
        return column_names, new_rows
    if selected_model == INVERTED_MODEL:
        new_rows = []
        for row in rows:
            cell_text = row[1]
        
            if cell_text != "Term not found" and cell_text != "No documents":
                padded_text = ", " + cell_text + ", "
                documents_in_cell = []
                for document_id in ordered_ids:
                    if ", " + document_id + ", " in padded_text:
                        documents_in_cell.append(document_id)
                cell_text = ", ".join(documents_in_cell)
            new_rows.append([row[0], cell_text])
        return column_names, new_rows

    new_column_names = [column_names[0]] + ordered_ids
    new_rows = []
    for row in rows:
        new_row = [row[0]]
        for document_id in ordered_ids:
            new_row.append(row[1 + natural_ids.index(document_id)])
        new_rows.append(new_row)
    return new_column_names, new_rows


def get_full_index_model(dataset, selected_model):
    if selected_model == POSITIONAL_MODEL:
        return dataset["positional_model"]
    if selected_model == INVERTED_MODEL:
        return dataset["inverted_model"]
    if selected_model == MATRIX_MODEL:
        return dataset["matrix_model"]
    raise ValueError("Unknown model: " + str(selected_model))


def build_full_index_data(dataset, selected_model):
    model = get_full_index_model(dataset, selected_model)
    if model is None:
        raise ValueError("The " + selected_model + " has not been built yet.")
    document_ids = model["document_ids"]
    entries = []
    if selected_model == POSITIONAL_MODEL:
        kind = "positional"
        index = model["index"]
        for term in sorted(index):
            postings = []
            for document_id in document_ids:
                if document_id in index[term]:
                    postings.append((document_id, list(index[term][document_id])))
            entries.append((term, postings))
    elif selected_model == INVERTED_MODEL:
        kind = "inverted"
        index = model["index"]
        for term in sorted(index):
        
            documents_with_term = set(index[term])
            ordered_documents = []
            for document_id in document_ids:
                if document_id in documents_with_term:
                    ordered_documents.append(document_id)
            entries.append((term, ordered_documents))
    else:
        kind = "matrix"
        matrix = model["matrix"]
        for term in sorted(matrix):
            entries.append((term, list(matrix[term])))
    return {"model": selected_model, "kind": kind, "document_ids": document_ids, "entries": entries}


def import_dataset(folder_path):

    if folder_path == "":
    
        return "error", "Please type or choose a dataset folder first."

    if not os.path.isdir(folder_path):
    
        return "error", "The selected path is not a valid folder."

    documents, error_message = read_documents(folder_path)

    if error_message != "":
    
        return "error", error_message

    st.session_state["spark_stopped"] = False
    spark, spark_error = start_spark()

    st.session_state["spark_error"] = spark_error

    if spark is None:
        return "error", "Spark could not start. Please check that Java is installed.\n\nDetails: " + spark_error

    try:
        positional_model = build_positional_index(spark, documents)
        inverted_model = build_inverted_index(spark, documents)
        matrix_model = build_term_matrix(spark, documents)
        ranking_data = build_ranking_data(spark, positional_model)

    except Exception as error:
    
        return "error", "The models could not be built.\n\nDetails: " + str(error)


    st.session_state["dataset"] = {"folder_path": folder_path, "documents": documents, "positional_model": positional_model, "inverted_model": inverted_model, "matrix_model": matrix_model, "ranking_data": ranking_data, "cache": {}}

    st.session_state["search"] = None

    return "success", "Dataset imported. All three models were built."


def browse_folder():

    code = "import tkinter\nfrom tkinter import filedialog\nroot = tkinter.Tk()\nroot.withdraw()\nroot.attributes('-topmost', True)\nprint(filedialog.askdirectory(title='Select the dataset folder'))\n"

    st.session_state["browse_error"] = ""

    try:
    
        answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)

    except Exception as error:
    
        st.session_state["browse_error"] = "The folder window could not be opened. Please type the folder path. (" + str(error) + ")"
        return

    lines = answer.stdout.strip().splitlines()

    if answer.returncode != 0:
    
        st.session_state["browse_error"] = "The folder window could not be opened. Please type the folder path."

    elif len(lines) > 0 and lines[-1].strip() != "":
    
        st.session_state["folder_input"] = lines[-1].strip()



def run_search(dataset, selected_model, query_text):

    search = {"model": selected_model, "query": query_text, "columns": [], "rows": [], "document_ids": [], "document_column": -1, "ranking": None, "status_kind": "error", "status_text": ""}

    if query_text.strip() == "":
        search["status_text"] = "The search box is empty."
        return search
    ranking_result = None
    try:
        if selected_model == POSITIONAL_MODEL:
            result = search_positional_boolean(dataset["positional_model"], query_text)
        elif selected_model == INVERTED_MODEL:
            result = search_inverted_boolean(dataset["inverted_model"], query_text)
        else:
            result = search_term_matrix_boolean(dataset["matrix_model"], query_text)
    
    
        if result["error"] == "" and len(result["matched_ids"]) > 0:
            query_words = get_scoring_words(query_text, selected_model == POSITIONAL_MODEL)
            ranking_result = calculate_ranking(dataset["ranking_data"], dataset["positional_model"], query_words, result["matched_ids"])
            ranking_result["query_text"] = query_text.strip()
    except Exception as error:
    
        search["status_text"] = "The search failed: " + str(error)
        return search

    if result["error"] != "":
        search["status_text"] = "Invalid query: " + result["error"]
        return search

    column_names = result["columns"]
    rows = result["rows"]
    document_ids = result["matched_ids"]
    if ranking_result is not None:
        column_names, rows = order_results_by_rank(selected_model, dataset["documents"], column_names, rows, ranking_result["ranked_ids"])
        document_ids = ranking_result["ranked_ids"]
    search["columns"] = column_names
    search["rows"] = rows
    search["document_ids"] = document_ids
    search["document_column"] = result["document_column"]
    search["ranking"] = ranking_result
    matched_count = len(result["matched_ids"])
    missing_terms = result["missing_terms"]

    if result["single_phrase"] != "":
        phrase_text = result["single_phrase"]
        if len(missing_terms) > 0:
            search["status_text"] = "No match. These words do not exist in the dataset: " + ", ".join(missing_terms)
        elif matched_count == 0:
            search["status_text"] = "No document contains the exact phrase \"" + phrase_text + "\". The words exist, but never next to each other in this order."
        else:
            search["status_kind"] = "success"
            search["status_text"] = "The exact phrase \"" + phrase_text + "\" was found in " + str(matched_count) + " document(s)."
        return search
    missing_text = ""
    if len(missing_terms) > 0:
        missing_text = " Term(s) not found: " + ", ".join(missing_terms)
    if matched_count == 0:
        search["status_text"] = "No document matches the query." + missing_text
    elif missing_text != "":
        search["status_text"] = "Query matched " + str(matched_count) + " document(s)." + missing_text
    else:
        search["status_kind"] = "success"
        search["status_text"] = "Query matched " + str(matched_count) + " document(s)."
    return search


def clear_search():

    st.session_state["query_input"] = ""

    st.session_state["search"] = None



def make_table(column_names, rows):

    return pd.DataFrame(rows, columns=column_names)


def show_table(column_names, rows, height="auto"):
    st.dataframe(make_table(column_names, rows), hide_index=True, width="stretch", height=height)


def show_document(documents, document_id):

    document_text = None
    for document in documents:
        if document[0] == document_id:
            document_text = document[1]

    if document_text is None:
        st.error("The document " + document_id + " could not be found.")
        return

    token_count = len(document_text.lower().split())

    st.markdown("**Document:** `" + document_id + "`   |   **Tokens:** " + str(token_count))

    with st.container(height=300, border=True):
        st.code(document_text, language=None, wrap_lines=True)



def get_full_index(dataset, selected_model):
    cache_key = "full index " + selected_model
    if cache_key not in dataset["cache"]:
        data = build_full_index_data(dataset, selected_model)
        if data["kind"] == "positional":
            rows = []
            for term, postings in data["entries"]:
                for document_id, positions in postings:
                    rows.append([term, document_id, "[" + ", ".join(str(position) for position in positions) + "]"])
            table = make_table(["Term", "Document ID", "Positions"], rows)
            explanation = "Each term lists its documents and all 1-based positions of the term in each document."

        elif data["kind"] == "inverted":
            rows = []
            for term, documents_with_term in data["entries"]:
                rows.append([term, len(documents_with_term), ", ".join(documents_with_term)])
            table = make_table(["Term", "Number of documents", "Documents"], rows)
            explanation = "Each term lists the documents that contain it. This model does not store positions."

        else:
            rows = []
            for term, values in data["entries"]:
                rows.append([term] + list(values))
            table = make_table(["Term"] + data["document_ids"], rows)
            explanation = "1 = the term appears in the document, 0 = it does not. Repeated occurrences are not counted."

        summary_text = str(len(data["entries"])) + " terms  |  " + str(len(data["document_ids"])) + " documents  |  " + explanation
        dataset["cache"][cache_key] = (summary_text, table)
    return dataset["cache"][cache_key]


def get_collection_tables(dataset):
    if "collection tables" not in dataset["cache"]:
        tables = build_collection_tables(dataset["ranking_data"], dataset["positional_model"])
        prepared_tables = []

        for tab_name, title, column_names, rows in tables:
            prepared_tables.append((tab_name, title, make_table(column_names, rows)))
        dataset["cache"]["collection tables"] = prepared_tables
    return dataset["cache"]["collection tables"]

st.title("Information Retrieval System")
st.caption("Import a folder of TXT documents, build three index models with Spark, then search them.")

st.sidebar.header("Dataset")
st.sidebar.text_input("Dataset folder", key="folder_input", placeholder="Type the path of a folder with TXT files")
browse_column, import_column = st.sidebar.columns(2)
browse_column.button("Browse...", on_click=browse_folder, width="stretch")
import_clicked = import_column.button("Import Dataset", type="primary", width="stretch")

if import_clicked:
    with st.spinner("Importing dataset and building indexes, please wait..."):
        st.session_state["import_message"] = import_dataset(st.session_state["folder_input"].strip())
    st.rerun()

if st.session_state["import_message"] is not None:
    message_kind, message_text = st.session_state["import_message"]
    if message_kind == "success":
        st.sidebar.success(message_text)

    else:
        st.sidebar.error(message_text)

if st.session_state["browse_error"] != "":
    st.sidebar.warning(st.session_state["browse_error"])

dataset = st.session_state["dataset"]
st.sidebar.divider()

if dataset is None:
    st.sidebar.info("No dataset imported yet.")

else:
    st.sidebar.markdown("**Dataset folder**")
    st.sidebar.code(dataset["folder_path"], language=None, wrap_lines=True)
    st.sidebar.metric("Number of imported documents", len(dataset["documents"]))

st.sidebar.divider()
st.sidebar.header("Index model")
st.sidebar.radio("Choose the index model", [POSITIONAL_MODEL, INVERTED_MODEL, MATRIX_MODEL], captions=["Exact positions of every word. Supports exact phrase search.", "Which documents contain each word.", "1 if a word exists in a document, 0 if not."], key="model_choice", label_visibility="collapsed")
selected_model = st.session_state["model_choice"]
spark = None

if not st.session_state["spark_stopped"] and st.session_state["spark_error"] == "":
    spark, spark_error = start_spark()
    st.session_state["spark_error"] = spark_error

status_column, button_column = st.columns([4, 1])
with status_column:
    if spark is not None:
        st.success("Spark status: ready (local mode).")
    elif st.session_state["spark_stopped"]:
        st.warning("Spark status: stopped. It starts again when you import a dataset. Searching still works.")
    else:
        st.error("Spark status: Spark could not start. Please check that Java is installed.\n\nDetails: " + st.session_state["spark_error"])
with button_column:
    if spark is not None:
    
        if st.button("Stop Spark", width="stretch"):
            try:
                spark.stop()
            except Exception:
                pass
            get_spark_session.clear()
            st.session_state["spark_stopped"] = True
            st.rerun()
    elif not st.session_state["spark_stopped"]:
    
        st.button("Try again", on_click=lambda: st.session_state.update(spark_error=""), width="stretch")



if dataset is None:
    st.info("Import a dataset folder from the sidebar to begin. Spark builds all three index models once, right after the import.")
else:
    search_tab, full_index_tab, collection_tab, documents_tab = st.tabs(["Search", "Full Index", "Collection Tables", "Documents"])


    with search_tab:
        st.subheader("Search with the " + selected_model)
    
        if selected_model == POSITIONAL_MODEL:
            st.caption("AND, OR, NOT (uppercase) and ( ). Consecutive words form an exact phrase, e.g. patient care AND NOT medical research.")
        else:
            st.caption("AND, OR, NOT (uppercase) and ( ). Consecutive words mean AND, e.g. patient care AND NOT medical.")
    
        with st.form("search_form", border=False):
            query_text = st.text_input("Query", key="query_input", placeholder="Type one or more words")
            search_button_column, clear_button_column, empty_column = st.columns([1, 1, 6])
            search_clicked = search_button_column.form_submit_button("Search", type="primary", width="stretch")
            clear_button_column.form_submit_button("Clear", on_click=clear_search, width="stretch")
    
        if search_clicked:
            st.session_state["search"] = run_search(dataset, selected_model, query_text)

        search = st.session_state["search"]
    
        if search is None:
            st.info("Type one or more words and click Search.")

        else:
            if search["status_kind"] == "success":
                st.success(search["status_text"])
            else:
                st.error(search["status_text"])
        
            if search["model"] != selected_model:
                st.warning("The results below were found with the " + search["model"] + ". Click Search again to use the " + selected_model + ".")
        
            if len(search["columns"]) > 0:
                st.markdown("**Results (" + search["model"] + ")**")
                show_table(search["columns"], search["rows"])
        
            if len(search["document_ids"]) > 0:
                st.markdown("**Documents in the results (" + str(len(search["document_ids"])) + ")**")
                chosen_id = st.selectbox("Choose a document to read", search["document_ids"], key="result_document_choice")
                show_document(dataset["documents"], chosen_id)
        
            if search["ranking"] is not None:
                with st.expander("Ranking Details - ranking for the query: " + search["ranking"]["query_text"]):
                    for title, column_names, rows in search["ranking"]["tables"]:
                        st.markdown("**" + title + "**")
                        show_table(column_names, rows)


    with full_index_tab:
        st.subheader("Full " + selected_model)
        try:
            summary_text, full_table = get_full_index(dataset, selected_model)
        except Exception as error:
            st.error("The full index could not be built.\n\nDetails: " + str(error))
        else:
            st.caption(summary_text)
            if len(full_table) == 0:
                st.info("This index contains no terms.")
            else:
                st.dataframe(full_table, hide_index=True, width="stretch", height=600)


    with collection_tab:
        st.subheader("Statistics of the whole collection (" + str(len(dataset["documents"])) + " documents)")
        try:
            collection_tables = get_collection_tables(dataset)
        except Exception as error:
            st.error("The collection tables could not be built.\n\nDetails: " + str(error))
        else:
        
            small_tabs = st.tabs([table_info[0] for table_info in collection_tables])
            for small_tab, table_info in zip(small_tabs, collection_tables):
                with small_tab:
                    st.markdown("**" + table_info[1] + "**")
                    st.dataframe(table_info[2], hide_index=True, width="stretch", height=500)


    with documents_tab:
        st.subheader("Imported documents")
    
        document_rows = []
        for document_id, document_text in dataset["documents"]:
            document_rows.append([document_id, len(document_text.lower().split())])
        show_table(["Document ID", "Tokens"], document_rows)
    
        all_ids = [document[0] for document in dataset["documents"]]
        chosen_id = st.selectbox("Choose a document to read", all_ids, key="all_documents_choice")
        show_document(dataset["documents"], chosen_id)
