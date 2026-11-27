from pyspark.sql import functions as F
# Shared Boolean query parser and evaluator.
import boolean_query

def build_inverted_index(spark, documents):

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

    # Turn every word into its own row (positions are not needed in this model).
    terms_df = words_df.select("document_id", F.explode(F.col("words")).alias("term"))


    # Remove empty terms (they only appear when a document is empty).
    terms_df = terms_df.filter(F.col("term") != "")

    # Group the rows by term and collect each document ID only once (a set has no repeats).
    grouped_df = terms_df.groupBy("term").agg(F.collect_set("document_id").alias("documents"))

    # Bring the small final result from Spark into a normal Python list.
    result_rows = grouped_df.collect()

    # Create an empty dictionary for the index: term -> list of document IDs.
    index = {}

    # Go through every row of the Spark result.
    for row in result_rows:
        # Get the term of this row.
        term = row["term"]
        # Get the list of document IDs of this row.
        term_documents = row["documents"]
        # Store the document IDs of this term.
        index[term] = term_documents

    # Create an empty list for the document IDs.
    document_ids = []

    # Go through every document in the original order.
    for document in documents:
        # The first item of the pair is the document ID.
        document_id = document[0]
        # Add the document ID to the list.
        document_ids.append(document_id)

    # Create the model dictionary.
    model = {}
    # Store the index inside the model.
    model["index"] = index
    # Store the ordered document IDs inside the model.
    model["document_ids"] = document_ids
    # Give the model back to the caller.
    return model


def search_inverted_index(model, search_words):

    # Set the column names of the result table.
    column_names = ["Term", "Documents"]

    # Create an empty list for the result rows.
    rows = []

    # Create an empty list for the terms that do not exist.
    missing_terms = []

    # Get the index from the model.
    index = model["index"]

    # Get the ordered document IDs from the model.
    document_ids = model["document_ids"]

    # Go through every searched term.
    for term in search_words:

        # Check if the term does not exist in the index.
        if term not in index:
            # Add a row that says the term was not found.
            rows.append([term, "Term not found"])
            # Remember that this term is missing.
            missing_terms.append(term)


        # Otherwise the term exists in the index.
        else:
            # Get the documents that contain this term (their order is not fixed yet).
            term_documents = index[term]

            # Create an empty list for the documents in the correct order.
            ordered_documents = []

            # Go through all documents in their normal order.
            for document_id in document_ids:
                # Check if this document contains the term.
                if document_id in term_documents:
                    # Add the document ID to the ordered list.
                    ordered_documents.append(document_id)

            # Join the document IDs into one text, for example "d1, d2".
            documents_text = ", ".join(ordered_documents)
            # Add one row: term and its documents.
            rows.append([term, documents_text])

    # Return the three results.
    return column_names, rows, missing_terms


def search_inverted_boolean(model, query_text):
    tree, error_message = boolean_query.parse_boolean_query(query_text, False)

    if error_message != "":
        return boolean_query.make_error_result(error_message)
    
    document_ids = model["document_ids"]
    leaves = boolean_query.collect_leaves(tree, False, [])

    # In term mode every leaf is one word. A term that is not in the index has no documents.
    terms = []
    leaf_sets = {}


    for phrase in boolean_query.get_distinct_phrases(leaves):

        term = phrase[0]
        terms.append(term)

        if term in model["index"]:
            leaf_sets[phrase] = set(model["index"][term])
        else:
            leaf_sets[phrase] = set()


    matched_set = boolean_query.evaluate_query_tree(tree, leaf_sets, set(document_ids))
    matched_ids = boolean_query.order_documents(matched_set, document_ids)

    # Reuse the existing search to build the "Term | Documents" rows.
    column_names, rows, missing_terms = search_inverted_index(model, terms)

    # Only a query with operators (not a single word) gets the final "Query result" row.
    if tree[0] != "WORDS":
        
        if len(matched_ids) > 0:
            result_text = ", ".join(matched_ids)
        else:
            result_text = "No documents"
        rows.append(["Query result", result_text])

    return boolean_query.make_search_result(column_names, rows, matched_ids, missing_terms, -1, "")
