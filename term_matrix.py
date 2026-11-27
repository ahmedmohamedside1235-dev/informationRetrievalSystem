# Import the Spark functions and give them the short name F.
from pyspark.sql import functions as F
# Shared Boolean query parser and evaluator.
import boolean_query


# This function builds the Term-Document Matrix with Spark.
# It receives the Spark session and a list of (document_id, text) pairs.
# It returns a dictionary that holds the model.
def build_term_matrix(spark, documents):

    # Create an empty list for the document IDs.
    document_ids = []

    # Go through every document in the original (natural) order.
    for document in documents:
        # The first item of the pair is the document ID.
        document_id = document[0]
        # Add the document ID to the list. This list will be the order of the columns.
        document_ids.append(document_id)

    # Create a Spark table with two columns: document_id and text.
    documents_df = spark.createDataFrame(documents, ["document_id", "text"])

    # Convert the text of every document to lowercase.
    lower_df = documents_df.withColumn("clean_text", F.lower(F.col("text")))

    # Replace every group of whitespace (spaces, tabs, new lines) with one single space.
    spaced_df = lower_df.withColumn("clean_text", F.regexp_replace(F.col("clean_text"), "\\s+", " "))

    # Remove the spaces at the start and at the end of the text.
    trimmed_df = spaced_df.withColumn("clean_text", F.trim(F.col("clean_text")))

    # Split the text into a list of words using the single space.
    words_df = trimmed_df.withColumn("words", F.split(F.col("clean_text"), " "))

    # Turn every word into its own row (one row for every occurrence of a word).
    terms_df = words_df.select("document_id", F.explode(F.col("words")).alias("term"))

    # Remove empty terms (they only appear when a document is empty).
    terms_df = terms_df.filter(F.col("term") != "")

    # Binary matrix: keep one row for every (term, document) pair and mark it with 1.
    # The number of occurrences (term frequency) is no longer kept here.
    presence_df = terms_df.select("term", "document_id").distinct().withColumn("present", F.lit(1))

    # Pivot: make one column for every document ID, using our ordered list of document IDs.
    matrix_df = presence_df.groupBy("term").pivot("document_id", document_ids).sum("present")

    # Replace every empty cell (a term that is not in a document) with 0.
    matrix_df = matrix_df.fillna(0)

    # Bring the small final result from Spark into a normal Python list.
    result_rows = matrix_df.collect()

    # Create an empty dictionary for the matrix: term -> list of 1/0 values.
    matrix = {}
    
    # Go through every row of the Spark result.
    for row in result_rows:
        # The first value of the row (number 0) is the term.
        term = row[0]
        # Create an empty list for the 1/0 values of this term.
        tf_values = []
        # Go through the document columns (they start at column number 1).
        for column_number in range(1, len(document_ids) + 1):
            # Add the 1/0 value of this document to the list.
            tf_values.append(row[column_number])
        # Store the 1/0 values of this term.
        matrix[term] = tf_values

    # Create the model dictionary.
    model = {}

    # Store the matrix inside the model.
    model["matrix"] = matrix

    # Store the ordered document IDs inside the model.
    model["document_ids"] = document_ids

    # Give the model back to the caller.
    return model


# This function searches the Term-Document Matrix.
# It receives the model and a list of lowercase search words.
# It returns the column names, the table rows, and the list of missing terms.
def search_term_matrix(model, search_words):

    # Get the matrix from the model.
    matrix = model["matrix"]

    # Get the ordered document IDs from the model.
    document_ids = model["document_ids"]

    # Start the column names with the Term column.
    column_names = ["Term"]

    # Go through every document ID.
    for document_id in document_ids:
        # Add one column for this document.
        column_names.append(document_id)

    # Create an empty list for the result rows.
    rows = []

    # Create an empty list for the terms that do not exist.
    missing_terms = []

    # Go through every searched term.
    for term in search_words:

        # Check if the term exists in the matrix.
        if term in matrix:
            # Start the row with the term.
            row = [term]
            # Go through the 1/0 values of this term.
            for tf_value in matrix[term]:
                # Add the 1/0 value to the row.
                row.append(tf_value)
            # Add the finished row to the result rows.
            rows.append(row)

        # Otherwise the term does not exist in the matrix.
        else:
            # Remember that this term is missing (no row is shown for it).
            missing_terms.append(term)

    # Return the three results.
    return column_names, rows, missing_terms


# Searches the binary Term-Document Matrix with a Boolean query (AND, OR, NOT, parentheses).
# Consecutive words are joined by an implicit AND. Returns the common result dictionary.
def search_term_matrix_boolean(model, query_text):
    tree, error_message = boolean_query.parse_boolean_query(query_text, False)

    if error_message != "":
        return boolean_query.make_error_result(error_message)

    document_ids = model["document_ids"]
    matrix = model["matrix"]
    leaves = boolean_query.collect_leaves(tree, False, [])

    # In term mode every leaf is one word. Its documents are the columns where the value is 1.
    # A term that is not in the matrix has no documents.
    terms = []
    leaf_sets = {}

    for phrase in boolean_query.get_distinct_phrases(leaves):
        term = phrase[0]
        terms.append(term)
        term_documents = set()

        if term in matrix:
            for column_number in range(len(document_ids)):
                if matrix[term][column_number] > 0:
                    term_documents.add(document_ids[column_number])
        leaf_sets[phrase] = term_documents

    matched_set = boolean_query.evaluate_query_tree(tree, leaf_sets, set(document_ids))
    matched_ids = boolean_query.order_documents(matched_set, document_ids)


    # Reuse the existing search to build the term rows (missing terms get no row).
    column_names, rows, missing_terms = search_term_matrix(model, terms)


    # Only a query with operators (not a single word) gets the final "Query result" row:
    # 1 means the document satisfies the whole query.
    if tree[0] != "WORDS":
        result_row = ["Query result"]

        for document_id in document_ids:
            if document_id in matched_set:
                result_row.append(1)
            else:
                result_row.append(0)

        rows.append(result_row)
        
    return boolean_query.make_search_result(column_names, rows, matched_ids, missing_terms, -1, "")
