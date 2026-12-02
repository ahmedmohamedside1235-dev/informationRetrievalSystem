MAX_NESTING = 50


                         #AND

        #patient care                medical research




def make_word_token(word):
    if word == "AND" or word == "OR" or word == "NOT":
        return (word, word)
    return ("WORD", word.lower())





def split_query_into_tokens(query_text):
    tokens = []
    current_word = ""
    for character in query_text:
        if character.isspace() or character == "(" or character == ")":
            if current_word != "":
                tokens.append(make_word_token(current_word))
                current_word = ""
            if character == "(":
                tokens.append(("LPAREN", "("))
            elif character == ")":
                tokens.append(("RPAREN", ")"))
        else:
            current_word = current_word + character
    if current_word != "":
        tokens.append(make_word_token(current_word))
    return tokens



def peek_kind(state):
    if state["position"] >= len(state["tokens"]):
        return "END"
    return state["tokens"][state["position"]][0]



def read_token(state):
    token = state["tokens"][state["position"]]
    state["position"] = state["position"] + 1
    return token



def previous_token(state):
    if state["position"] == 0:
        return None
    return state["tokens"][state["position"] - 1]



def describe_missing_operand(state):
    kind = peek_kind(state)
    previous = previous_token(state)
    if previous is None:
        previous_kind = "START"
    else:
        previous_kind = previous[0]
    if kind == "RPAREN" and previous_kind == "LPAREN":
        return "Empty parentheses: there is nothing between ( and )."
    if kind == "RPAREN" and previous_kind == "START":
        return "Unmatched ): there is no matching (."
    if kind == "END" and previous_kind == "LPAREN":
        return "Unmatched (: a closing ) is missing."
    if kind == "AND" or kind == "OR":
        if previous_kind == "AND" or previous_kind == "OR" or previous_kind == "NOT":
            return "Two operators in a row: " + previous_kind + " " + kind + "."
        return kind + " needs an operand before it."
    if previous_kind == "AND" or previous_kind == "OR" or previous_kind == "NOT":
        return previous_kind + " needs an operand after it."
    return "An operand is missing."



def describe_unexpected_token(state):
    kind = peek_kind(state)
    if kind == "END":
        return "Unmatched (: a closing ) is missing."
    if kind == "RPAREN":
        return "Unmatched ): there is no matching (."
    if kind == "NOT":
        return "Missing AND or OR before NOT (write x AND NOT y)."
    token_text = state["tokens"][state["position"]][1]
    return "Missing AND or OR before " + token_text + "."





def parse_primary(state):
    kind = peek_kind(state)
    if kind == "WORD":
        words = [read_token(state)[1]]
        if state["group_words"]:
            while peek_kind(state) == "WORD":
                words.append(read_token(state)[1])
        return ("WORDS", words)
    if kind == "LPAREN":
        read_token(state)
        state["depth"] = state["depth"] + 1
        if state["depth"] > MAX_NESTING:
            raise ValueError("Parentheses are nested too deeply (maximum " + str(MAX_NESTING) + " levels).")
        node = parse_or_expression(state)
        if peek_kind(state) != "RPAREN":
            raise ValueError(describe_unexpected_token(state))
        read_token(state)
        state["depth"] = state["depth"] - 1
        return node
    raise ValueError(describe_missing_operand(state))




def parse_not_expression(state):
    negations = 0
    while peek_kind(state) == "NOT":
        read_token(state)
        negations = negations + 1
    node = parse_primary(state)
    if negations % 2 == 1:
        node = ("NOT", node)
    return node





def parse_and_expression(state):
    children = [parse_not_expression(state)]
    while True:
        next_kind = peek_kind(state)
        if next_kind == "AND":
            read_token(state)
            children.append(parse_not_expression(state))
        elif next_kind == "WORD" and previous_token(state)[0] == "WORD":
            children.append(parse_not_expression(state))
        else:
            break
    if len(children) == 1:
        return children[0]
    return ("AND", children)



def parse_or_expression(state):
    children = [parse_and_expression(state)]
    while peek_kind(state) == "OR":
        read_token(state)
        children.append(parse_and_expression(state))
    if len(children) == 1:
        return children[0]
    return ("OR", children)




def parse_boolean_query(query_text, group_words):
    tokens = split_query_into_tokens(query_text)
    if len(tokens) == 0:
        return None, "The query is empty."
    state = {}
    state["tokens"] = tokens
    state["position"] = 0
    state["depth"] = 0
    state["group_words"] = group_words
    try:
        tree = parse_or_expression(state)
        if state["position"] < len(tokens):
            raise ValueError(describe_unexpected_token(state))
    except ValueError as error:
        return None, str(error)
    except RecursionError:
        return None, "The query is too complex."
    return tree, ""




def collect_leaves(tree, negated, found):
    kind = tree[0]

    if kind == "WORDS":
        found.append((tuple(tree[1]), negated))

    elif kind == "NOT":
        collect_leaves(tree[1], not negated, found)
        
    else:
        for child in tree[1]:
            collect_leaves(child, negated, found)

    return found



def get_distinct_phrases(leaves):
    phrases = []
    for leaf in leaves:
        if leaf[0] not in phrases:
            phrases.append(leaf[0])
    return phrases



def get_positive_phrases(leaves):
    phrases = []
    for leaf in leaves:
        if not leaf[1] and leaf[0] not in phrases:
            phrases.append(leaf[0])
    return phrases





def evaluate_query_tree(tree, leaf_sets, all_document_ids):
    kind = tree[0]
    if kind == "WORDS":
        return set(leaf_sets[tuple(tree[1])])
    if kind == "NOT":
        return all_document_ids - evaluate_query_tree(tree[1], leaf_sets, all_document_ids)
    result = evaluate_query_tree(tree[1][0], leaf_sets, all_document_ids)
    for child in tree[1][1:]:
        child_set = evaluate_query_tree(child, leaf_sets, all_document_ids)
        if kind == "AND":
            result = result & child_set
        else:
            result = result | child_set
    return result



def order_documents(matched_set, document_ids):
    ordered_ids = []
    for document_id in document_ids:
        if document_id in matched_set:
            ordered_ids.append(document_id)
    return ordered_ids




def make_search_result(column_names, rows, matched_ids, missing_terms, document_column, single_phrase):
    result = {}
    result["columns"] = column_names
    result["rows"] = rows
    result["matched_ids"] = matched_ids
    result["missing_terms"] = missing_terms
    result["error"] = ""
    result["document_column"] = document_column
    result["single_phrase"] = single_phrase
    return result



def make_error_result(error_message):
    result = make_search_result([], [], [], [], -1, "")
    result["error"] = error_message
    return result
