from pyspark.sql import functions as F
import boolean_query



def build_term_matrix(spark, documents):
    document_ids = []

    for document in documents:                                                                  #("d1" , "patient care")  ("d2" , "medical research")
        document_id = document[0]
        document_ids.append(document_id)   #["d1" , "d2"....]

    documents_df = spark.createDataFrame(documents, ["document_id", "text"])                                        #* table contain documents_id and text content
    lower_df = documents_df.withColumn("clean_text", F.lower(F.col("text")))                                        #* convert all text to lower case  
    spaced_df = lower_df.withColumn("clean_text", F.regexp_replace(F.col("clean_text"), "\\s+", " "))               #* remove all space to one space between words
    trimmed_df = spaced_df.withColumn("clean_text", F.trim(F.col("clean_text")))                                    #* remove all space from start and end
    words_df = trimmed_df.withColumn("words", F.split(F.col("clean_text"), " "))                                    #* split to word from space ["patient" , "care" , "medical"]
    terms_df = words_df.select("document_id", F.explode(F.col("words")).alias("term"))                              #* ["d1" , "patient"] ["d1" , "care"]
    terms_df = terms_df.filter(F.col("term") != "")                                                                 #* remove the empty term
    presence_df = terms_df.select("term", "document_id").distinct().withColumn("present", F.lit(1))                 #* [patient   d1   1] row      [care   d1    1] row   d1 d2 
    matrix_df = presence_df.groupBy("term").pivot("document_id", document_ids).sum("present")                       #* build matrix  
    matrix_df = matrix_df.fillna(0)
    result_rows = matrix_df.collect()
    matrix = {}
    
    for row in result_rows:
        term = row[0]  #"patient" [1 0 1 0]
        tf_values = []
    
        for column_number in range(1, len(document_ids) + 1):
            tf_values.append(row[column_number])
    
        matrix[term] = tf_values               

#   matrix = {
#     "patient": [1, 0, 1],
#     "care": [1, 1, 1],
#     "medical": [0, 1, 0]
#   }

    model = {}
    model["matrix"] = matrix
    model["document_ids"] = document_ids
    return model


def search_term_matrix(model, search_words):  #patient care
    matrix = model["matrix"]
    document_ids = model["document_ids"]
    column_names = ["Term"] 

    for document_id in document_ids:
        column_names.append(document_id)

    rows = []
    missing_terms = []

    for term in search_words:
        if term in matrix:
            row = [term]

            for tf_value in matrix[term]:
                row.append(tf_value) 

            rows.append(row)
    
        else:
            missing_terms.append(term)

    return column_names, rows, missing_terms


def search_term_matrix_boolean(model, query_text):
    tree, error_message = boolean_query.parse_boolean_query(query_text, False)

    if error_message != "":
        return boolean_query.make_error_result(error_message)

    document_ids = model["document_ids"]
    matrix = model["matrix"]
    leaves = boolean_query.collect_leaves(tree, False, [])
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
    column_names, rows, missing_terms = search_term_matrix(model, terms)

    if tree[0] != "WORDS":
        result_row = ["Query result"]

        for document_id in document_ids:
            if document_id in matched_set:
                result_row.append(1)

            else:
                result_row.append(0)

        rows.append(result_row)
    return boolean_query.make_search_result(column_names, rows, matched_ids, missing_terms, -1, "")
