
import math
from pyspark.sql import functions as F
import boolean_query

MAX_DETAIL_DOCUMENTS = 10


def build_ranking_data(spark, positional_model):
    document_ids = positional_model["document_ids"]
    total_documents = len(document_ids)


    rows = []
    for term in positional_model["index"]:
        for document_id in positional_model["index"][term]:
            raw_tf = len(positional_model["index"][term][document_id])
            rows.append((term, document_id, raw_tf))
    tf_table = spark.createDataFrame(rows, "term string, document_id string, raw_tf int")


    df_table = tf_table.groupBy("term").agg(F.count("document_id").alias("df"))
    idf_table = df_table.withColumn("idf", F.log10(F.lit(total_documents) / F.col("df")))


    weights = tf_table.join(idf_table, "term")
    weights = weights.withColumn("tf_idf", (1 + F.log10(F.col("raw_tf"))) * F.col("idf"))


    squares = weights.withColumn("square", F.col("tf_idf") * F.col("tf_idf"))
    length_table = squares.groupBy("document_id").agg(F.sqrt(F.sum("square")).alias("vector_length"))


    document_frequency = {}
    idf = {}
    for row in idf_table.collect():
        document_frequency[row["term"]] = row["df"]
        idf[row["term"]] = row["idf"]
        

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


def calculate_weighted_tf(raw_tf):
    if raw_tf > 0:
        return 1 + math.log10(raw_tf)
    return 0.0


def format_number(value):
    return "%.4f" % value


def calculate_ranking(ranking_data, positional_model, query_words, returned_ids):
    index = positional_model["index"]
    total_documents = ranking_data["total_documents"]


    query_terms = []
    query_tf = {}
    for word in query_words:
        if word not in query_tf:
            query_terms.append(word)
            query_tf[word] = 0
        query_tf[word] = query_tf[word] + 1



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


    rows = []
    for term in query_terms:
        rows.append([term, str(query_tf[term]), format_number(query_weighted_tf[term]),
                     format_number(query_tf_idf[term]), format_number(query_normalized[term])])
    title = "Query terms (query vector length = " + format_number(query_length) + ")"
    tables.append((title, ["Query Term", "Query TF", "Weighted TF", "Query TF-IDF", "Normalized Query Weight"], rows))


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


    rows = []
    for document_id in returned_ids:
        rows.append([document_id, format_number(ranking_data["document_length"][document_id])])
    tables.append(("Document vector lengths (documents returned by the query)", ["Document", "Vector Length"], rows))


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