# ranking.py - TF-IDF weights and cosine-similarity ranking.
#
# Formulas (all logarithms are base 10):
#   N             = number of documents in the collection
#   Raw TF        = number of occurrences of a term in a document
#   DF            = number of documents that contain the term
#   IDF           = log10(N / DF)
#   Weighted TF   = 1 + log10(raw TF) when raw TF > 0, otherwise 0
#   TF-IDF        = weighted TF * IDF
#   Vector length = square root of the sum of the squared TF-IDF weights
#   Normalized    = TF-IDF / vector length (0 when the length is 0)
#   Similarity    = sum of (normalized query weight * normalized document weight)
#
# The collection statistics (DF, IDF and the vector length of every document) are
# calculated once with Spark when the dataset is imported.
# The query calculations are plain Python and only cover the documents returned by the query.
# Raw TF is the number of positions of a term in the Positional Index.
# Only the words that are not under a NOT are scored. NOT only decides which documents
# are returned. The words under a NOT do not contribute to the query vector or to the similarity.

import math
from pyspark.sql import functions as F
import boolean_query

# The scoring table is shown for this many top-ranked documents at most.
MAX_DETAIL_DOCUMENTS = 10


# Calculates N, DF, IDF and the vector length of every document with Spark.
# Returns a dictionary with four items:
#   total_documents, document_frequency {term: DF}, idf {term: IDF}, document_length {document: length}
def build_ranking_data(spark, positional_model):
    document_ids = positional_model["document_ids"]
    total_documents = len(document_ids)

    # One row for every (term, document) pair, with the raw TF (the number of positions).
    rows = []
    for term in positional_model["index"]:
        for document_id in positional_model["index"][term]:
            raw_tf = len(positional_model["index"][term][document_id])
            rows.append((term, document_id, raw_tf))
    tf_table = spark.createDataFrame(rows, "term string, document_id string, raw_tf int")

    # DF: in how many documents does each term appear. IDF = log10(N / DF).
    df_table = tf_table.groupBy("term").agg(F.count("document_id").alias("df"))
    idf_table = df_table.withColumn("idf", F.log10(F.lit(total_documents) / F.col("df")))

    # TF-IDF of every term in every document: (1 + log10(raw TF)) * IDF.
    weights = tf_table.join(idf_table, "term")
    weights = weights.withColumn("tf_idf", (1 + F.log10(F.col("raw_tf"))) * F.col("idf"))

    # Vector length of a document: square root of the sum of its squared TF-IDF weights.
    squares = weights.withColumn("square", F.col("tf_idf") * F.col("tf_idf"))
    length_table = squares.groupBy("document_id").agg(F.sqrt(F.sum("square")).alias("vector_length"))

    # Bring the small results from Spark into dictionaries.
    document_frequency = {}
    idf = {}
    for row in idf_table.collect():
        document_frequency[row["term"]] = row["df"]
        idf[row["term"]] = row["idf"]
    # A document without any term has no vector, so its length stays 0.
    document_length = {}
    for document_id in document_ids:
        document_length[document_id] = 0.0
    for row in length_table.collect():
        document_length[row["document_id"]] = row["vector_length"]

    ranking_data = {}
    ranking_data["total_documents"] = total_documents
    ranking_data["document_frequency"] = document_frequency
    ranking_data["idf"] = idf
    ranking_data["document_length"] = document_length
    return ranking_data


# Returns the words that are scored: the words of the query that are not under a NOT.
# Repeated words are kept, so a word repeated in the query has a higher query TF.
# It uses the same parse as the Boolean search, so NOT binds as it does in the search:
#   Positional Index (group_words=True): NOT excludes the whole phrase that follows it.
#   Inverted Index and Term-Document Matrix (group_words=False): NOT excludes one word.
# The query was already checked by the search, so a parse error is not expected here.
def get_scoring_words(query_text, group_words):
    tree, error_message = boolean_query.parse_boolean_query(query_text, group_words)
    if error_message != "":
        raise ValueError(error_message)
    scoring_words = []
    for words, negated in boolean_query.collect_leaves(tree, False, []):
        if not negated:
            for word in words:
                scoring_words.append(word)
    return scoring_words


# Weighted TF = 1 + log10(raw TF) when raw TF > 0, otherwise 0.
def calculate_weighted_tf(raw_tf):
    if raw_tf > 0:
        return 1 + math.log10(raw_tf)
    return 0.0


# Shows a number with 4 decimals. The calculations themselves use the full value.
def format_number(value):
    return "%.4f" % value


# Calculates the similarity of every returned document and builds the calculation tables.
# returned_ids are the documents returned by the query, in natural order.
# Returns a dictionary with ranked_ids (best first), similarity {document: score}
# and tables, a list of (title, column_names, rows) for the GUI.
def calculate_ranking(ranking_data, positional_model, query_words, returned_ids):
    index = positional_model["index"]
    total_documents = ranking_data["total_documents"]

    # The distinct query terms in order, and how many times each one appears in the query.
    query_terms = []
    query_tf = {}
    for word in query_words:
        if word not in query_tf:
            query_terms.append(word)
            query_tf[word] = 0
        query_tf[word] = query_tf[word] + 1

    # Query vector. A term that is not in the collection has DF 0, so its IDF is undefined.
    # Such a term gets IDF 0 and therefore weight 0.
    idf = {}
    query_weighted_tf = {}
    query_tf_idf = {}
    sum_of_squares = 0.0
    for term in query_terms:
        idf[term] = ranking_data["idf"].get(term, 0.0)
        query_weighted_tf[term] = calculate_weighted_tf(query_tf[term])
        query_tf_idf[term] = query_weighted_tf[term] * idf[term]
        sum_of_squares = sum_of_squares + query_tf_idf[term] * query_tf_idf[term]
    query_length = math.sqrt(sum_of_squares)
    query_normalized = {}
    for term in query_terms:
        if query_length > 0:
            query_normalized[term] = query_tf_idf[term] / query_length
        else:
            query_normalized[term] = 0.0

    # Similarity of every returned document. The rows are kept for the scoring tables.
    similarity = {}
    document_rows = {}
    for document_id in returned_ids:
        vector_length = ranking_data["document_length"][document_id]
        rows = []
        score = 0.0
        for term in query_terms:
            raw_tf = 0
            if term in index and document_id in index[term]:
                raw_tf = len(index[term][document_id])
            weighted_tf = calculate_weighted_tf(raw_tf)
            tf_idf = weighted_tf * idf[term]
            if vector_length > 0:
                normalized = tf_idf / vector_length
            else:
                normalized = 0.0
            product = normalized * query_normalized[term]
            score = score + product
            rows.append([term, raw_tf, weighted_tf, tf_idf, normalized, query_normalized[term], product])
        similarity[document_id] = score
        document_rows[document_id] = rows

    # Ranking: highest similarity first. Equal scores keep the natural document order.
    # The score is rounded to 12 decimals so tiny floating-point differences count as ties.
    sort_list = []
    position = 0
    for document_id in returned_ids:
        sort_list.append((-round(similarity[document_id], 12), position, document_id))
        position = position + 1
    sort_list.sort()
    ranked_ids = []
    for item in sort_list:
        ranked_ids.append(item[2])

    tables = []

    # Table 1: the query terms.
    rows = []
    for term in query_terms:
        rows.append([term, str(query_tf[term]), format_number(query_weighted_tf[term]),
                     format_number(query_tf_idf[term]), format_number(query_normalized[term])])
    title = "Query terms (query vector length = " + format_number(query_length) + ")"
    tables.append((title, ["Query Term", "Query TF", "Weighted TF", "Query TF-IDF", "Normalized Query Weight"], rows))

    # Table 2: DF and IDF. IDF is not defined when the term is not in the collection.
    rows = []
    for term in query_terms:
        document_frequency = ranking_data["document_frequency"].get(term, 0)
        if document_frequency > 0:
            idf_text = format_number(idf[term])
        else:
            idf_text = "-"
        rows.append([term, str(document_frequency), idf_text])
    title = "Document frequency and IDF (N = " + str(total_documents) + " documents)"
    tables.append((title, ["Term", "DF", "IDF"], rows))

    # Table 3: the vector lengths of the returned documents.
    rows = []
    for document_id in returned_ids:
        rows.append([document_id, format_number(ranking_data["document_length"][document_id])])
    tables.append(("Document vector lengths (documents returned by the query)", ["Document", "Vector Length"], rows))

    # Table 4: one scoring table for each of the best-ranked documents.
    column_names = ["Term", "Document Raw TF", "Document Weighted TF", "Document TF-IDF",
                    "Normalized TF-IDF", "Query Normalized Weight", "Product"]
    rank = 0
    for document_id in ranked_ids[:MAX_DETAIL_DOCUMENTS]:
        rank = rank + 1
        rows = []
        for item in document_rows[document_id]:
            rows.append([item[0], str(item[1]), format_number(item[2]), format_number(item[3]),
                         format_number(item[4]), format_number(item[5]), format_number(item[6])])
        rows.append(["Similarity", "", "", "", "", "", format_number(similarity[document_id])])
        title = "Document " + document_id + " (rank " + str(rank) + ", similarity " + format_number(similarity[document_id]) + ")"
        tables.append((title, column_names, rows))

    # Table 5: the final ranking of all returned documents.
    rows = []
    rank = 0
    for document_id in ranked_ids:
        rank = rank + 1
        rows.append([str(rank), document_id, format_number(similarity[document_id])])
    title = "Final ranking"
    if len(ranked_ids) > MAX_DETAIL_DOCUMENTS:
        title = title + " (scoring tables are shown for the top " + str(MAX_DETAIL_DOCUMENTS) + " of " + str(len(ranked_ids)) + " documents)"
    if similarity[ranked_ids[0]] == 0:
        title = title + " - all similarities are 0, so the documents stay in natural order"
    tables.append((title, ["Rank", "Document", "Similarity"], rows))

    ranking_result = {}
    ranking_result["ranked_ids"] = ranked_ids
    ranking_result["similarity"] = similarity
    ranking_result["tables"] = tables
    return ranking_result


# Builds the tables of the whole collection: every term against every document.
# Nothing is limited: all unique terms and all documents are included, also the zeros.
# It reuses the existing statistics and formulas: TF-IDF = weighted TF * IDF, and
# normalized TF-IDF = TF-IDF / document vector length (0 when the length is 0).
# Returns a list of (tab_name, title, column_names, rows). Terms are in alphabetical order,
# documents are in natural order.
def build_collection_tables(ranking_data, positional_model):
    index = positional_model["index"]
    document_ids = positional_model["document_ids"]
    terms = sorted(index.keys())
    matrix_columns = ["Term"] + document_ids

    tf_rows = []
    weighted_tf_rows = []
    df_idf_rows = []
    tf_idf_rows = []
    normalized_rows = []
    for term in terms:
        idf = ranking_data["idf"][term]
        tf_row = [term]
        weighted_tf_row = [term]
        tf_idf_row = [term]
        normalized_row = [term]
        for document_id in document_ids:
            raw_tf = 0
            if document_id in index[term]:
                raw_tf = len(index[term][document_id])
            tf_idf = calculate_weighted_tf(raw_tf) * idf
            vector_length = ranking_data["document_length"][document_id]
            if vector_length > 0:
                normalized = tf_idf / vector_length
            else:
                normalized = 0.0
            tf_row.append(str(raw_tf))
            weighted_tf_row.append(format_number(calculate_weighted_tf(raw_tf)))
            tf_idf_row.append(format_number(tf_idf))
            normalized_row.append(format_number(normalized))
        tf_rows.append(tf_row)
        weighted_tf_rows.append(weighted_tf_row)
        df_idf_rows.append([term, str(ranking_data["document_frequency"][term]), format_number(idf)])
        tf_idf_rows.append(tf_idf_row)
        normalized_rows.append(normalized_row)

    # The vector length of every document in the collection, not only the returned ones.
    length_rows = []
    for document_id in document_ids:
        length_rows.append([document_id, format_number(ranking_data["document_length"][document_id])])

    size = str(len(terms)) + " terms x " + str(len(document_ids)) + " documents"
    tables = []
    tables.append(("TF", "Term frequency (TF) matrix, raw counts: " + size, matrix_columns, tf_rows))
    tables.append(("Weighted TF", "Weighted TF matrix (1 + log10(TF) when TF > 0, otherwise 0): " + size, matrix_columns, weighted_tf_rows))
    tables.append(("DF and IDF", "Document frequency (DF) and IDF = log10(N / DF), N = " + str(ranking_data["total_documents"]) + " documents: " + str(len(terms)) + " terms", ["Term", "DF", "IDF"], df_idf_rows))
    tables.append(("TF-IDF", "TF-IDF matrix (weighted TF x IDF): " + size, matrix_columns, tf_idf_rows))
    tables.append(("Vector lengths", "Document vector lengths: all " + str(len(document_ids)) + " documents", ["Document", "Vector Length"], length_rows))
    tables.append(("Normalized TF-IDF", "Normalized TF-IDF matrix (TF-IDF / vector length): " + size, matrix_columns, normalized_rows))
    return tables