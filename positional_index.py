from pyspark.sql import functions as F
import boolean_query

# patient 1 10 19 35  
# 10  11 


 


def build_positional_index(spark, documents):
    documents_df = spark.createDataFrame(documents, ["document_id", "text"])
    lower_df = documents_df.withColumn("clean_text", F.lower(F.col("text")))
    spaced_df = lower_df.withColumn("clean_text", F.regexp_replace(F.col("clean_text"), "\\s+", " "))
    trimmed_df = spaced_df.withColumn("clean_text", F.trim(F.col("clean_text")))
    words_df = trimmed_df.withColumn("words", F.split(F.col("clean_text"), " "))
    terms_df = words_df.select("document_id", F.posexplode(F.col("words")).alias("zero_position", "term"))     #* same explode but add the position for each word
    terms_df = terms_df.filter(F.col("term") != "")
    terms_df = terms_df.withColumn("position", F.col("zero_position") + 1)
    grouped_df = terms_df.groupBy("term", "document_id").agg(F.sort_array(F.collect_list("position")).alias("positions"))      #* patient [1,2,5] d1
    result_rows = grouped_df.collect() #care  d1 [1,2,5]
    index = {}

    for row in result_rows:
        term = row["term"]
        document_id = row["document_id"]
        positions = row["positions"]

        if term not in index:    
            index[term] = {}
        index[term][document_id] = positions


        # index = {
        #     "patient": {
        #         "d1": [1, 4],
        #         "d2": [3]
        #     },

        #     "care": {
        #         "d1": [2],
        #         "d2": [2]
        #     }
        # }

    document_ids = []

    for document in documents:
        document_id = document[0]
        document_ids.append(document_id)

    model = {}
    model["index"] = index
    model["document_ids"] = document_ids

    return model

def positions_to_text(positions):
    position_texts = []

    for position in positions:
        position_texts.append(str(position))

    return ", ".join(position_texts)

def search_positional_index(model, search_words):
    column_names = ["Term", "Document ID", "Positions"]
    rows = []
    missing_terms = []
    index = model["index"]
    document_ids = model["document_ids"]

    for term in search_words:
        if term not in index:
            rows.append([term, "Term not found", "-"])
            missing_terms.append(term)

        else:
            term_documents = index[term]

            for document_id in document_ids:
                if document_id in term_documents:
                    positions_text = positions_to_text(term_documents[document_id])
                    rows.append([term, document_id, positions_text])
    return column_names, rows, missing_terms        #["patient" , "d1" , "1,2,5"]


# patient care       
# patient ahmed

def search_positional_phrase(model, phrase_words):
    column_names = ["Matched document", "Starting positions", "Phrase token ranges"]
    rows = []
    missing_terms = []
    index = model["index"]
    document_ids = model["document_ids"]
    phrase_length = len(phrase_words)

    if phrase_length == 0:
        return column_names, rows, missing_terms
    
    for word in phrase_words:
        if word not in index and word not in missing_terms:
            missing_terms.append(word)

    if len(missing_terms) > 0:
        return column_names, rows, missing_terms
    
    for document_id in document_ids:
        all_words_found = True

        for word in phrase_words:
            if document_id not in index[word]:  #d2  patient d3  care d3
                all_words_found = False

        if all_words_found:
            starting_positions = [] #1
            token_ranges = []
            first_word_positions = index[phrase_words[0]][document_id] # patient => 1 , 2, 3  care => 2 , 4 , 6

            for start_position in first_word_positions:
                is_match = True

                for offset in range(1, phrase_length): 
                    word = phrase_words[offset]
                    wanted_position = start_position + offset

                    if wanted_position not in index[word][document_id]:
                        is_match = False

                if is_match:            
                    end_position = start_position + phrase_length - 1
                    starting_positions.append(start_position)  #1 - 2
                    token_ranges.append(str(start_position) + "-" + str(end_position))

    
            if len(starting_positions) > 0:
                starting_text = positions_to_text(starting_positions)
                ranges_text = ", ".join(token_ranges)
                rows.append([document_id, starting_text, ranges_text])
                
    return column_names, rows, missing_terms

def search_positional_boolean(model, query_text):
    tree, error_message = boolean_query.parse_boolean_query(query_text, True)

    if error_message != "":
        return boolean_query.make_error_result(error_message)
    
    document_ids = model["document_ids"]
    leaves = boolean_query.collect_leaves(tree, False, [])
    distinct_phrases = boolean_query.get_distinct_phrases(leaves)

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

    if tree[0] == "WORDS":
        phrase = distinct_phrases[0]

        for document_id in matched_ids:
            rows.append(rows_by_phrase[phrase][document_id])

        return boolean_query.make_search_result(phrase_columns, rows, matched_ids, missing_terms, 0, " ".join(phrase))
    
    positive_phrases = boolean_query.get_positive_phrases(leaves)

    for document_id in matched_ids:
        found_phrase = False

        for phrase in positive_phrases:
            phrase_row = rows_by_phrase[phrase].get(document_id)

            if phrase_row is not None:
                rows.append([document_id, " ".join(phrase), phrase_row[1], phrase_row[2]])
                found_phrase = True


        if not found_phrase:
            rows.append([document_id, "-", "-", "-"])

    column_names = ["Matched document", "Phrase", "Starting positions", "Phrase token ranges"]
    return boolean_query.make_search_result(column_names, rows, matched_ids, missing_terms, 0, "")



# AND OR NOT (and or not) 
# patient care
# patient AND care
# patient AND care AND medical AND research
# patient care AND NOT medical research 

# patient AND care AND medical AND research