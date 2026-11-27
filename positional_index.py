# Import the Spark functions and give them the short name F.
from pyspark.sql import functions as F
# Shared Boolean query parser and evaluator.
import boolean_query

def build_positional_index(spark, documents):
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

    # Turn every word into its own row, together with its place in the list (starting at 0).
    terms_df = words_df.select("document_id", F.posexplode(F.col("words")).alias("zero_position", "term"))

    # Remove empty terms (they only appear when a document is empty).
    terms_df = terms_df.filter(F.col("term") != "")

    # Add 1 to every position, because our positions start at 1.
    terms_df = terms_df.withColumn("position", F.col("zero_position") + 1)

    # Group the rows by term and document, and collect all positions into a sorted list.
    grouped_df = terms_df.groupBy("term", "document_id").agg(F.sort_array(F.collect_list("position")).alias("positions"))

    # Bring the small final result from Spark into a normal Python list.
    result_rows = grouped_df.collect()

    # Create an empty dictionary for the index: term -> document -> positions.
    index = {}

    # Go through every row of the Spark result.
    for row in result_rows:

        # Get the term of this row.
        term = row["term"]

        # Get the document ID of this row.
        document_id = row["document_id"]

        # Get the list of positions of this row.
        positions = row["positions"]

        # Check if this term is new in the dictionary.
        if term not in index:
            # Create an empty dictionary for this term.
            index[term] = {}

        # Store the positions of this term inside this document.
        index[term][document_id] = positions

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


# This function converts a list of positions like [1, 4] into the text "1, 4".
def positions_to_text(positions):

    # Create an empty list for the positions as text.
    position_texts = []

    # Go through every position number.
    for position in positions:
        # Convert the number to text and add it to the list.
        position_texts.append(str(position))

    # Join the texts with a comma and a space.
    return ", ".join(position_texts)

def search_positional_index(model, search_words):
    # Set the column names of the result table.
    column_names = ["Term", "Document ID", "Positions"]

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
            rows.append([term, "Term not found", "-"])
            # Remember that this term is missing.
            missing_terms.append(term)
        # Otherwise the term exists in the index.
        else:
            # Get all documents (and positions) of this term.
            term_documents = index[term]
            # Go through the documents in their normal order.
            for document_id in document_ids:
                # Check if the term appears in this document.
                if document_id in term_documents:
                    # Convert the positions to text, for example "1, 4".
                    positions_text = positions_to_text(term_documents[document_id])
                    # Add one row: term, document ID, positions.
                    rows.append([term, document_id, positions_text])
    # Return the three results.
    return column_names, rows, missing_terms


def search_positional_phrase(model, phrase_words):

    # Set the column names of the result table.
    column_names = ["Matched document", "Starting positions", "Phrase token ranges"]

    # Create an empty list for the result rows.
    rows = []

    # Create an empty list for the phrase words that do not exist in the dataset.
    missing_terms = []

    # Get the index from the model.
    index = model["index"]

    # Get the ordered document IDs from the model.
    document_ids = model["document_ids"]

    # Count how many words the phrase has.
    phrase_length = len(phrase_words)

    # Check if the phrase has no words.
    if phrase_length == 0:
        # There is nothing to search, so return an empty result.
        return column_names, rows, missing_terms
    
    # Go through every word of the phrase.
    for word in phrase_words:
        # Check if the word is not in the index and is not in the missing list yet.
        if word not in index and word not in missing_terms:
            # Remember that this word is missing.
            missing_terms.append(word)

    # Check if at least one phrase word does not exist in the dataset.
    if len(missing_terms) > 0:
        # The phrase cannot match, so return no rows.
        return column_names, rows, missing_terms
    
    # Go through the documents in their normal order.
    for document_id in document_ids:
        # Assume at first that every phrase word is inside this document.
        all_words_found = True
        # Go through every word of the phrase.
        for word in phrase_words:
            # Check if this word does not appear in this document.
            if document_id not in index[word]:
                # This document cannot contain the phrase.
                all_words_found = False

        # Only continue if every phrase word is inside this document.
        if all_words_found:
            # Create an empty list for the starting positions of the phrase.
            starting_positions = []

            # Create an empty list for the token ranges, for example "1-2".
            token_ranges = []

            # Get the positions of the first phrase word in this document (already sorted).
            first_word_positions = index[phrase_words[0]][document_id]

            # Try every position of the first word as a possible start of the phrase.
            for start_position in first_word_positions:

                # Assume at first that the phrase matches from this start position.
                is_match = True

                # Check the other words of the phrase, one by one.
                for offset in range(1, phrase_length):

                    # Get the word that must appear at this offset.
                    word = phrase_words[offset]

                    # Calculate the position where this word must appear.
                    wanted_position = start_position + offset

                    # Check if the word does not appear at that exact position.
                    if wanted_position not in index[word][document_id]:
                        # The phrase does not match from this start position.
                        is_match = False

                # Check if every word of the phrase was found in the right place.
                if is_match:
                    # Calculate the position of the last word of the phrase.
                    end_position = start_position + phrase_length - 1

                    # Save the starting position.
                    starting_positions.append(start_position)

                    # Save the token range, for example "1-2".
                    token_ranges.append(str(start_position) + "-" + str(end_position))

            # Check if the phrase was found at least once in this document.
            if len(starting_positions) > 0:

                # Convert the starting positions to text, for example "1, 7".
                starting_text = positions_to_text(starting_positions)

                # Join the token ranges into one text, for example "1-2, 7-8".
                ranges_text = ", ".join(token_ranges)

                # Add one row for this document.
                rows.append([document_id, starting_text, ranges_text])

    # Return the three results.
    return column_names, rows, missing_terms

def search_positional_boolean(model, query_text):
    tree, error_message = boolean_query.parse_boolean_query(query_text, True)

    if error_message != "":
        return boolean_query.make_error_result(error_message)
    
    document_ids = model["document_ids"]
    leaves = boolean_query.collect_leaves(tree, False, [])
    distinct_phrases = boolean_query.get_distinct_phrases(leaves)

    # For every distinct phrase keep its rows by document ID. The rows hold the starting
    # positions and token ranges, and their document IDs are the documents of the phrase.
    leaf_sets = {}
    rows_by_phrase = {}
    missing_terms = []
    phrase_columns = []


    for phrase in distinct_phrases:
        phrase_columns, phrase_rows, phrase_missing = search_positional_phrase(model, list(phrase))
        rows_by_document = {}

        for row in phrase_rows:
            rows_by_document[row[0]] = row

        rows_by_phrase[phrase] = rows_by_document

        leaf_sets[phrase] = set(rows_by_document.keys())

        for word in phrase_missing:
            if word not in missing_terms:
                missing_terms.append(word)


    matched_set = boolean_query.evaluate_query_tree(tree, leaf_sets, set(document_ids))
    matched_ids = boolean_query.order_documents(matched_set, document_ids)

    rows = []

    # A query that is one single phrase keeps the existing three-column phrase table.
    if tree[0] == "WORDS":
        phrase = distinct_phrases[0]
        for document_id in matched_ids:
            rows.append(rows_by_phrase[phrase][document_id])
        return boolean_query.make_search_result(phrase_columns, rows, matched_ids, missing_terms, 0, " ".join(phrase))
    
    # A compound query adds a Phrase column. A matched document shows one row for every
    # phrase it contains, but only phrases that are not under a NOT (a negated phrase
    # is not part of the reason why a document matched).
    positive_phrases = boolean_query.get_positive_phrases(leaves)

    for document_id in matched_ids:
        found_phrase = False

        for phrase in positive_phrases:
            phrase_row = rows_by_phrase[phrase].get(document_id)

            if phrase_row is not None:
                rows.append([document_id, " ".join(phrase), phrase_row[1], phrase_row[2]])
                found_phrase = True

        # A document that matched only through NOT has no phrase to show.
        if not found_phrase:
            rows.append([document_id, "-", "-", "-"])

    column_names = ["Matched document", "Phrase", "Starting positions", "Phrase token ranges"]
    
    return boolean_query.make_search_result(column_names, rows, matched_ids, missing_terms, 0, "")
