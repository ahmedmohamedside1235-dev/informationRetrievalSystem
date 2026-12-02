from pyspark.sql import functions as F
import boolean_query

def build_inverted_index(spark, documents):
    documents_df = spark.createDataFrame(documents, ["document_id", "text"])
    lower_df = documents_df.withColumn("clean_text", F.lower(F.col("text")))
    spaced_df = lower_df.withColumn("clean_text", F.regexp_replace(F.col("clean_text"), "\\s+", " "))
    trimmed_df = spaced_df.withColumn("clean_text", F.trim(F.col("clean_text")))
    words_df = trimmed_df.withColumn("words", F.split(F.col("clean_text"), " "))
    terms_df = words_df.select("document_id", F.explode(F.col("words")).alias("term"))
    terms_df = terms_df.filter(F.col("term") != "")
    grouped_df = terms_df.groupBy("term").agg(F.collect_set("document_id").alias("documents"))   
    result_rows = grouped_df.collect()
    index = {}

    # index = {
    #     "patient": ["d1", "d2"],
    #     "care": ["d1", "d2", "d3"],
    #     "medical": ["d2", "d3"]
    # }

    for row in result_rows:
        term = row["term"]
        term_documents = row["documents"]
        index[term] = term_documents #"patient": ["d1", "d2"]

    document_ids = []

    for document in documents:
        document_id = document[0]
        document_ids.append(document_id)

    model = {}
    model["index"] = index
    model["document_ids"] = document_ids

    return model


def search_inverted_index(model, search_words):
    column_names = ["Term", "Documents"]
    rows = []
    missing_terms = []
    index = model["index"]
    document_ids = model["document_ids"]

# query => patient care
# index = {
#     "patient": ["d1", "d2"],
#     "care": ["d1", "d2", "d3"],
#     "medical": ["d2", "d3"]
# }

    for term in search_words:   # patient
        if term not in index:
            rows.append([term, "Term not found"])
            missing_terms.append(term)

        else:
            term_documents = index[term]  #["d1", "d2"]
            ordered_documents = []

            for document_id in document_ids:
                if document_id in term_documents:
                    ordered_documents.append(document_id)

            documents_text = ", ".join(ordered_documents)   # d1 , d2
            rows.append([term, documents_text])  # patient  d1 , d2

    return column_names, rows, missing_terms    

def search_inverted_boolean(model, query_text):
    tree, error_message = boolean_query.parse_boolean_query(query_text, False)

    if error_message != "":
        return boolean_query.make_error_result(error_message)
    
    document_ids = model["document_ids"]
    leaves = boolean_query.collect_leaves(tree, False, [])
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
    column_names, rows, missing_terms = search_inverted_index(model, terms)

    if tree[0] != "WORDS":
        if len(matched_ids) > 0:
            result_text = ", ".join(matched_ids)

        else:
            result_text = "No documents"

        rows.append(["Query result", result_text])
    return boolean_query.make_search_result(column_names, rows, matched_ids, missing_terms, -1, "")
