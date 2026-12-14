
import streamlit as st
import pandas as pd
import re
import os
import unicodedata
import nltk
import math

from nltk.stem import PorterStemmer


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Search Engine",
    page_icon="🔎",
    layout="wide"
)


# ==================================================
# CUTE BABY PINK THEME
# ==================================================

st.markdown(
    """
    <style>
    :root {
        --pink-main: #f4a9c8;
        --pink-dark: #d96b9d;
        --pink-soft: #fff0f6;
        --pink-pale: #fff8fb;
        --pink-border: #f6c9dc;
        --text-main: #553747;
    }

    /* Main page background with soft decorative circles */
    .stApp {
        background:
            radial-gradient(circle at 8% 12%, rgba(255, 190, 218, .42) 0 70px, transparent 72px),
            radial-gradient(circle at 94% 22%, rgba(255, 215, 232, .55) 0 105px, transparent 107px),
            radial-gradient(circle at 82% 88%, rgba(248, 199, 220, .30) 0 85px, transparent 87px),
            linear-gradient(135deg, #fff9fc 0%, #fff0f6 48%, #fffafd 100%);
        color: var(--text-main);
    }

    [data-testid="stHeader"] {
        background: rgba(255, 248, 252, .82);
    }

    .main .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffeaf3 0%, #fff5f9 58%, #fffafd 100%);
        border-right: 1px solid #f7d2e2;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #684458;
    }

    /* Main title and section headings */
    h1 {
        color: #bd5f8c !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2, h3, h4 {
        color: #a94f7b !important;
        font-weight: 750 !important;
    }

    /* Soft card-like containers */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stExpander"],
    [data-testid="stFileUploader"],
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border-radius: 18px !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--pink-border) !important;
        background: rgba(255, 255, 255, .72);
    }

    /* Inputs and dropdowns */
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    [data-baseweb="select"] > div {
        background: #fffafd !important;
        border: 1px solid #efbfd3 !important;
        border-radius: 13px !important;
        color: #553747 !important;
    }

    .stTextInput input:focus,
    .stTextArea textarea:focus {
        border-color: #df85ad !important;
        box-shadow: 0 0 0 2px rgba(223, 133, 173, .16) !important;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #ed9fc1, #d875a4) !important;
        color: white !important;
        border: 0 !important;
        border-radius: 14px !important;
        padding: .55rem 1.2rem !important;
        font-weight: 700 !important;
        box-shadow: 0 5px 14px rgba(197, 91, 139, .18);
        transition: all .18s ease-in-out;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        background: linear-gradient(135deg, #df85ad, #c85f91) !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(197, 91, 139, .24);
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #9e5c7d !important;
        font-weight: 650 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #c35489 !important;
        border-bottom-color: #df85ad !important;
    }

    /* Tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #f1c5d8;
        background: rgba(255, 255, 255, .88);
        overflow: hidden;
    }

    /* Alerts and status messages */
    [data-testid="stAlert"] {
        border-radius: 15px !important;
        border: 1px solid #f3c5d9 !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] section {
        background: rgba(255, 250, 253, .88);
        border: 1px dashed #e6a2bf !important;
        border-radius: 16px !important;
    }

    /* Cute decorative divider */
    hr {
        border: none !important;
        height: 2px !important;
        background: linear-gradient(90deg, transparent, #edb1ca, #f7d5e3, transparent) !important;
        margin: 1.5rem 0 !important;
    }

    /* Small labels and captions */
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #987187 !important;
    }

    /* Rounded scrollbars */
    ::-webkit-scrollbar {
        width: 9px;
        height: 9px;
    }

    ::-webkit-scrollbar-thumb {
        background: #e8a6c2;
        border-radius: 20px;
    }

    ::-webkit-scrollbar-track {
        background: #fff2f7;
    }

    /* Decorative sparkle beside the app heading */
    h1::after {
        content: "  ✿";
        color: #e59abb;
        font-size: .72em;
        vertical-align: middle;
    }

    @media (max-width: 768px) {
        .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.title("🔎 Search Engine")
st.markdown(
    "### 🎀 Information Retrieval Project  ✨"
)

st.caption(
    "🌸 Index Construction | Boolean Retrieval | "
    "Phrase Queries | Soundex | Skip Pointers 🌷"
)


# ==================================================
# 2. INITIALIZATION
# ==================================================

stemmer = PorterStemmer()

try:
    nltk.download("stopwords", quiet=True)

    from nltk.corpus import stopwords

    STOP_WORDS = set(stopwords.words("english"))

except Exception:

    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "in", "on", "at", "of", "to", "for", "and",
        "or", "but", "with", "by", "from", "as",
        "it", "this", "that", "these", "those",
        "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would",
        "can", "could", "should", "i", "you", "he",
        "she", "we", "they", "my", "your", "his",
        "her", "our", "their"
    }


# ==================================================
# 3. TOKENIZATION
# ==================================================

def tokenize(text):

    tokens = re.findall(
        r"[^\W_]+(?:[-‐‑‒–—][^\W_]+)*",
        text,
        flags=re.UNICODE
    )

    return tokens


# ==================================================
# 4. NORMALIZATION
# ==================================================

def normalize_word(word):

    # Case Folding
    word = word.lower()

    # Accent Normalization
    word = unicodedata.normalize("NFKD", word)

    word = "".join(
        char for char in word
        if not unicodedata.combining(char)
    )

    # Hyphen Removal
    word = re.sub(r"[-‐‑‒–—]", "", word)

    # Punctuation Removal
    word = re.sub(r"[^\w]", "", word)

    return word


# ==================================================
# 5. DOCUMENT PROCESSING
# ==================================================

def process_document(text):

    original_tokens = tokenize(text)

    filtered_tokens = []
    all_tokens = []
    processing_details = []

    for position, original in enumerate(original_tokens):

        normalized = normalize_word(original)

        if not normalized:
            continue

        # Stemming
        stemmed = stemmer.stem(normalized)

        # Keep all words for Positional Index
        all_tokens.append((stemmed, position))

        # Stop Words Removal
        if normalized not in STOP_WORDS:

            filtered_tokens.append(stemmed)

        processing_details.append({
            "Original Word": original,
            "Normalized Word": normalized,
            "Stemmed Word": stemmed,
            "Stop Word": (
                "Yes" if normalized in STOP_WORDS else "No"
            )
        })

    return (
        original_tokens,
        filtered_tokens,
        all_tokens,
        processing_details
    )


# ==================================================
# 6. LOAD DOCUMENTS
# ==================================================

st.sidebar.header("📂 Document Collection")

uploaded_files = st.sidebar.file_uploader(
    "Upload TXT Documents",
    type=["txt"],
    accept_multiple_files=True
)

documents = {}

if uploaded_files:

    for file in uploaded_files:

        content = file.read().decode(
            "utf-8",
            errors="replace"
        )

        documents[file.name] = content

else:

    folder = "Documents"

    if os.path.exists(folder):

        txt_files = [
            filename
            for filename in os.listdir(folder)
            if filename.lower().endswith(".txt")
            and re.search(r"\d+", filename)
         ]

        for filename in sorted(txt_files,key=lambda x: int(re.search(r"\d+", x).group())):

            if filename.lower().endswith(".txt"):

                path = os.path.join(folder, filename)

                with open(
                    path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    documents[filename] = file.read()


if not documents:

    st.warning(
        "Please upload TXT documents or put your files "
        "inside the Documents folder."
    )

    st.stop()


document_names = list(documents.keys())

document_ids = {
    filename: i + 1
    for i, filename in enumerate(document_names)
}

doc_ids = list(document_ids.values())

st.sidebar.success(
    f"{len(documents)} Documents Loaded"
)


# ==================================================
# 7. PROCESS DOCUMENTS
# ==================================================

processed_documents = {}

processing_results = {}

inverted_index = {}

positional_index = {}

# Keep original normalized words for phonetic search.
# Soundex should compare original terms, not stemmed terms.
soundex_index = {}

for filename, original_text in documents.items():

    doc_id = document_ids[filename]

    (
        original_tokens,
        filtered_tokens,
        all_tokens,
        processing_details
    ) = process_document(original_text)

    processed_documents[doc_id] = filtered_tokens

    processing_results[doc_id] = {
        "Original": original_tokens,
        "Filtered": filtered_tokens,
        "Details": processing_details
    }

    # ----------------------------------------------
    # Inverted Index
    # ----------------------------------------------

    for word in set(filtered_tokens):

        if word not in inverted_index:

            inverted_index[word] = []

        inverted_index[word].append(doc_id)

    # ----------------------------------------------
    # Soundex Vocabulary Index (original normalized words)
    # ----------------------------------------------

    original_terms = set()
    for original_token in original_tokens:
        normalized_original = normalize_word(original_token)
        if normalized_original and normalized_original not in STOP_WORDS:
            original_terms.add(normalized_original)

    for original_term in original_terms:
        soundex_index.setdefault(original_term, []).append(doc_id)

    # ----------------------------------------------
    # Positional Index
    # ----------------------------------------------

    for word, position in all_tokens:

        if word not in positional_index:

            positional_index[word] = {}

        if doc_id not in positional_index[word]:

            positional_index[word][doc_id] = []

        positional_index[word][doc_id].append(position)


# Sort Posting Lists

for word in inverted_index:

    inverted_index[word].sort()


for word in positional_index:

    for doc_id in positional_index[word]:

        positional_index[word][doc_id].sort()

for word in soundex_index:
    soundex_index[word].sort()


# ==================================================
# 8. BOOLEAN TERM-DOCUMENT MATRIX
# ==================================================

def build_boolean_matrix(terms=None):

    if terms is None:

        terms = sorted(inverted_index.keys())

    else:

        terms = sorted(set(terms))

    matrix_data = {}

    # Each term becomes a row, and each document becomes a column.
    for term in terms:

        row_values = []

        postings = inverted_index.get(term, [])

        for filename in document_names:

            doc_id = document_ids[filename]

            row_values.append(
                1 if doc_id in postings else 0
            )

        matrix_data[term] = row_values

    df = pd.DataFrame(
        matrix_data,
        index=document_names
    ).T

    df.index.name = "Terms"
    df.columns.name = "Documents"

    return df


# ==================================================
# 9. QUERY PROCESSING
# ==================================================

def process_query(query, remove_stopwords=True):

    tokens = tokenize(query)

    processed = []

    for token in tokens:

        normalized = normalize_word(token)

        if not normalized:
            continue

        if (
            remove_stopwords
            and normalized in STOP_WORDS
        ):
            continue

        processed.append(
            stemmer.stem(normalized)
        )

    return processed


def expand_wildcard(term):

    """Expand a trailing-prefix wildcard using indexed vocabulary."""

    if not term.endswith("*"):
        normalized = normalize_word(term)
        return [stemmer.stem(normalized)] if normalized else []

    prefix = normalize_word(term[:-1])

    # Require at least three characters before the wildcard.
    if len(prefix) < 3:
        raise ValueError("Wildcard search requires at least 3 characters before *. ")

    # Match against the stemmed terms stored in the inverted index.
    stemmed_prefix = stemmer.stem(prefix)

    return sorted(
        word for word in inverted_index
        if word.startswith(stemmed_prefix)
    )


# ==================================================
# 10. SKIP POINTERS
# ==================================================

def make_skips(postings):

    skips = {}

    step = math.isqrt(len(postings))

    if step > 1:

        for i in range(
            0,
            len(postings) - step,
            step
        ):

            skips[i] = i + step

    return skips


# ==================================================
# 11. INTERSECTION FUNCTION
# ==================================================

def intersection(a, b, use_skips):

    i = 0
    j = 0

    comparisons = 0

    result = []

    details = []

    skip_a = make_skips(a) if use_skips else {}

    skip_b = make_skips(b) if use_skips else {}

    while i < len(a) and j < len(b):

        comparisons += 1

        details.append(
            f"({a[i]}, {b[j]})"
        )

        if a[i] == b[j]:

            result.append(a[i])

            i += 1
            j += 1

        elif a[i] < b[j]:

            matched = False

            if use_skips:

                while i in skip_a:

                    next_i = skip_a[i]

                    comparisons += 1

                    details.append(
                        f"({a[next_i]}, {b[j]}) [Skip]"
                    )

                    if a[next_i] <= b[j]:

                        i = next_i

                        if a[i] == b[j]:

                            result.append(a[i])

                            i += 1
                            j += 1

                            matched = True

                            break

                    else:

                        break

            if not matched:

                i += 1

        else:

            matched = False

            if use_skips:

                while j in skip_b:

                    next_j = skip_b[j]

                    comparisons += 1

                    details.append(
                        f"({a[i]}, {b[next_j]}) [Skip]"
                    )

                    if b[next_j] <= a[i]:

                        j = next_j

                        if b[j] == a[i]:

                            result.append(b[j])

                            i += 1
                            j += 1

                            matched = True

                            break

                    else:

                        break

            if not matched:

                j += 1

    return result, comparisons, details


# ==================================================
# 12. BOOLEAN RETRIEVAL
# ==================================================

def boolean_retrieval(query):

    tokens = re.findall(
        r"\(|\)|AND\b|OR\b|NOT\b|[^\W_]+(?:[-‐‑‒–—][^\W_]+)*\*?",
        query,
        flags=re.IGNORECASE | re.UNICODE
    )

    if not tokens:

        raise ValueError("Empty query.")

    # Normalize query terms without removing stop words
    parsed_tokens = []

    for token in tokens:

        upper = token.upper()

        if upper in ("AND", "OR", "NOT", "(", ")"):

            parsed_tokens.append(upper)

        else:

            if token.endswith("*"):

                prefix = normalize_word(token[:-1])

                if prefix:
                    parsed_tokens.append(("WILDCARD", prefix))

            else:

                normalized = normalize_word(token)

                if normalized:

                    parsed_tokens.append(
                        stemmer.stem(normalized)
                    )

    position = 0

    steps = []

    universe = set(doc_ids)

    # ----------------------------------------------
    # Primary: Term or Parenthesized Expression
    # ----------------------------------------------

    def parse_primary():

        nonlocal position

        if position >= len(parsed_tokens):

            raise ValueError(
                "Expected a search term."
            )

        token = parsed_tokens[position]

        if token == "(":

            position += 1

            result = parse_or()

            if (
                position >= len(parsed_tokens)
                or parsed_tokens[position] != ")"
            ):

                raise ValueError(
                    "Missing closing parenthesis."
                )

            position += 1

            return result

        if isinstance(token, str) and token in ("AND", "OR", "NOT", ")"):

            raise ValueError(
                f"Unexpected operator: {token}"
            )

        position += 1

        if isinstance(token, tuple) and token[0] == "WILDCARD":

            prefix = token[1]
            matching_terms = expand_wildcard(prefix + "*")
            result = set()

            for matched_term in matching_terms:
                result.update(inverted_index.get(matched_term, []))

            steps.append(
                f"Wildcard '{prefix}*' expanded to: {matching_terms}"
            )
            steps.append(
                f"Wildcard result -> {sorted(result)}"
            )
            return result

        result = set(
            inverted_index.get(token, [])
        )

        steps.append(
            f"Term '{token}' -> {sorted(result)}"
        )

        return result

    # ----------------------------------------------
    # NOT
    # ----------------------------------------------

    def parse_not():

        nonlocal position

        if (
            position < len(parsed_tokens)
            and parsed_tokens[position] == "NOT"
        ):

            position += 1

            operand = parse_not()

            result = universe - operand

            steps.append(
                f"NOT operation: {sorted(result)}"
            )

            return result

        return parse_primary()

    # ----------------------------------------------
    # AND
    # ----------------------------------------------

    def parse_and():

        nonlocal position

        result = parse_not()

        while (
            position < len(parsed_tokens)
            and parsed_tokens[position] == "AND"
        ):

            position += 1

            right = parse_not()

            result = result.intersection(right)

            steps.append(
                f"AND operation: {sorted(result)}"
            )

        return result

    # ----------------------------------------------
    # OR
    # ----------------------------------------------

    def parse_or():

        nonlocal position

        result = parse_and()

        while (
            position < len(parsed_tokens)
            and parsed_tokens[position] == "OR"
        ):

            position += 1

            right = parse_and()

            result = result.union(right)

            steps.append(
                f"OR operation: {sorted(result)}"
            )

        return result

    final_result = parse_or()

    if position != len(parsed_tokens):

        raise ValueError(
            "Invalid query syntax. Check your operators."
        )

    return final_result, steps, parsed_tokens


# ==================================================
# 13. PHRASE QUERY
# ==================================================


def phrase_query(query):

    original_tokens = tokenize(query)

    # Keep the original positions before removing stop words.
    terms_with_positions = []

    for position, token in enumerate(original_tokens):

        normalized = normalize_word(token)

        if not normalized:
            continue

        # Remove stop words but preserve original positions.
        if normalized in STOP_WORDS:
            continue

        stemmed = stemmer.stem(normalized)

        terms_with_positions.append(
            (stemmed, position)
        )

    if not terms_with_positions:
        return [], [], {}

    terms = [
        term for term, position in terms_with_positions
    ]

    # Check that all remaining terms exist in the positional index.
    for term in terms:

        if term not in positional_index:
            return [], terms, {}

    # Find documents containing all query terms.
    common_docs = set(
        positional_index[terms[0]].keys()
    )

    for term in terms[1:]:

        common_docs.intersection_update(
            positional_index[term].keys()
        )

    results = []
    matched_positions = {}

    # Use the first retained term as the anchor.
    first_term, first_offset = terms_with_positions[0]

    for doc_id in sorted(common_docs):

        first_positions = positional_index[
            first_term
        ][doc_id]

        for position in first_positions:

            # Recover the original starting position of the query.
            start = position - first_offset

            if start < 0:
                continue

            matched = True

            # Check each remaining term at its original query offset.
            for term, original_offset in terms_with_positions[1:]:

                expected_position = start + original_offset

                term_positions = positional_index[
                    term
                ][doc_id]

                if expected_position not in term_positions:

                    matched = False
                    break

            if matched:

                matched_positions.setdefault(
                    doc_id, []
                ).append(start)

        if doc_id in matched_positions:
            results.append(doc_id)

    return results, terms, matched_positions

# ==================================================
# 14. SOUNDEX ALGORITHM
# ==================================================

def soundex(word):

    word = normalize_word(word)

    word = re.sub(
        r"[^a-z]",
        "",
        word
    )

    if not word:

        return ""

    codes = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2",
        "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6"
    }

    first_letter = word[0].upper()

    result = first_letter

    previous_code = codes.get(word[0], "")

    for char in word[1:]:

        code = codes.get(char, "")

        if code:

            if code != previous_code:

                result += code

            previous_code = code

        elif char in "aeiouy":

            previous_code = ""

        # H and W do not reset the previous code

    return (result + "000")[:4]


# ==================================================
# 15. DISPLAY DOCUMENT RESULTS
# ==================================================

def display_documents(results):

    if not results:

        st.warning("No matching documents found.")

        return

    st.success(
        f"{len(results)} matching document(s) found."
    )

    for doc_id in sorted(results):

        filename = document_names[doc_id - 1]

        st.markdown(
            f"**Document {doc_id}: {filename}**"
        )


# ==================================================
# 16. MODEL SELECTION
# ==================================================

st.divider()

st.sidebar.header("⚙️ Search Models")

model = st.sidebar.selectbox(
    "Select a Model",
    [
        "Index Construction",
        "Boolean Retrieval",
        "Phrase Query",
        "Soundex Search",
        "Skip Pointer Intersection"
    ]
)


# ==================================================
# 17. INDEX CONSTRUCTION INTERFACE
# ==================================================

if model == "Index Construction":

    st.header("1. Index Construction")

    selected_doc = st.selectbox(
        "Select a Document",
        document_names
    )

    selected_doc_id = document_ids[selected_doc]
    data = processing_results[selected_doc_id]

    # Display only the vocabulary found in the selected document.
    # Posting lists still refer to the complete collection.
    selected_doc_terms = sorted(set(data["Filtered"]))

    st.subheader("1. Original Document")

    st.text_area(
        "Document Content",
        documents[selected_doc],
        height=150,
        disabled=True
    )

    st.subheader("2. After Tokenization")
    st.write(data["Original"])

    st.subheader(
        "3. After Normalization, Stop Words Removal and Stemming"
    )

    st.dataframe(
        pd.DataFrame(data["Details"]),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("4. Final Processed Tokens")
    st.write(data["Filtered"])

    st.divider()

    st.header("5. Inverted Index")
    st.caption(
        f"Terms are limited to {selected_doc}. Posting Lists show "
        "all documents in the collection that contain each term."
    )

    inverted_rows = [
        {
            "Term": word,
            "Posting List": inverted_index.get(word, [])
        }
        for word in selected_doc_terms
    ]

    if inverted_rows:
        st.dataframe(
            pd.DataFrame(inverted_rows),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No terms remain after stop-word removal in this document.")

    st.divider()

    st.header("6. Positional Index")
    st.caption(
        f"Only terms found in {selected_doc} are displayed. "
        "Their positions are shown in every document where they occur."
    )

    positional_rows = []

    for word in selected_doc_terms:
        term_postings = positional_index.get(word, {})

        for posting_doc_id in sorted(term_postings):
            positional_rows.append({
                "Term": word,
                "Document": document_names[posting_doc_id - 1],
                "Document ID": posting_doc_id,
                "Positions": ", ".join(
                    map(str, term_postings[posting_doc_id])
                )
            })

    if positional_rows:
        st.dataframe(
            pd.DataFrame(positional_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Term": st.column_config.TextColumn(
                    "Term",
                    width="medium"
                ),
                "Document": st.column_config.TextColumn(
                    "Document",
                    width="medium"
                ),
                "Document ID": st.column_config.NumberColumn(
                    "Document ID",
                    width="small"
                ),
                "Positions": st.column_config.TextColumn(
                    "Positions",
                    width="large"
                )
            }
        )
    else:
        st.info("No positional-index entries to display.")

    st.divider()

    st.header("7. Skip Pointers")
    st.caption(
        "Choose a term from the selected document. Its posting list "
        "and skip pointers are calculated across the full collection."
    )

    if selected_doc_terms:
        selected_term = st.selectbox(
            "Select a Term",
            selected_doc_terms
        )

        postings = inverted_index.get(selected_term, [])
        skips = make_skips(postings)

        st.write("Selected Term:", selected_term)
        st.write("Posting List:", postings)

        skip_rows = []

        for i, value in enumerate(postings):
            skip_rows.append({
                "Position": i,
                "Document ID": value,
                "Document": document_names[value - 1],
                "Skip Destination": (
                    postings[skips[i]] if i in skips else "-"
                )
            })

        if skip_rows:
            st.dataframe(
                pd.DataFrame(skip_rows),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No posting-list entries are available.")
    else:
        st.info(
            "Skip pointers cannot be displayed because "
            "the selected document has no indexed terms."
        )


# ==================================================
# 18. BOOLEAN RETRIEVAL INTERFACE
# ==================================================

elif model == "Boolean Retrieval":

    st.header("Boolean Retrieval Model")

    st.markdown(
        "Enter a Boolean Query using AND, OR, NOT, parentheses, "
        "and prefix wildcards (e.g. comp*). Use at least 3 letters before *."
    )

   # st.info(
   #     "Example: technology AND science\n\n"
   #     "Example: technology OR computer\n\n"
   #     "Example: technology AND NOT science\n\n"
   #     "Example: technology AND (science OR computer)"
   # )

    # ----------------------------------------------
    # Display Complete Boolean Matrix
    # ----------------------------------------------

   # st.subheader("1. Term-Document Boolean Matrix")

   # st.caption(
   #     "Rows represent Terms. "
   #     "Columns represent Documents. "
   #     "1 = Term exists in the document, 0 = Term does not exist."
   # )

   # full_matrix = build_boolean_matrix()

   # st.dataframe(
   #     full_matrix,
   #     use_container_width=True
   # )

   # st.divider()

    # ----------------------------------------------
    # User Query
    # ----------------------------------------------

    st.subheader("2. Enter Your Query")

    query = st.text_input(
        "Boolean Search Query",
       # placeholder="comp* AND alg*"
    )

    if st.button("Search", type="primary"):

        if query.strip():

            try:

                results, steps, query_tokens = (
                    boolean_retrieval(query)
                )

                # ----------------------------------
                # Query Terms
                # ----------------------------------

                query_terms = set()

                for token in query_tokens:
                    if isinstance(token, tuple) and token[0] == "WILDCARD":
                        query_terms.update(
                            expand_wildcard(token[1] + "*")
                        )
                    elif isinstance(token, str) and token not in (
                        "AND", "OR", "NOT", "(", ")"
                    ):
                        query_terms.add(token)

                query_terms = sorted(query_terms)

                st.divider()

                st.subheader(
                    "3. Query Term-Document Matrix"
                )

                query_matrix = build_boolean_matrix(
                    query_terms
                )

                st.dataframe(
                    query_matrix,
                    use_container_width=True
                )

                # ----------------------------------
                # Query Evaluation
                # ----------------------------------

                st.divider()

                st.subheader(
                    "4. Query Evaluation Steps"
                )

                for i, step in enumerate(steps, start=1):

                    st.write(
                        f"**Step {i}:** {step}"
                    )

                # ----------------------------------
                # Final Results
                # ----------------------------------

                st.divider()

                st.subheader(
                    "5. Final Retrieved Documents"
                )

                display_documents(results)

                st.write(
                    "**Final Document IDs:**",
                    sorted(results)
                )

            except ValueError as error:

                st.error(str(error))

        else:

            st.warning("Please enter a query.")


# ==================================================
# 19. PHRASE QUERY INTERFACE
# ==================================================

elif model == "Phrase Query":

    st.header("Phrase Query Model")

    st.info(
        "Search for an exact sequence of words "
        "in the same order and consecutive positions."
    )

    query = st.text_input(
        "Enter a Phrase",
       # placeholder="information retrieval"
    )

    if st.button("Search Phrase", type="primary"):

        if query.strip():

            results, terms, positions = phrase_query(
                query
            )

            st.subheader("1. Processed Query")

            st.write(terms)

            st.subheader("2. Positional Index Matching")

            if terms:

                for term in terms:

                    st.write(
                        f"{term} -> "
                        f"{positional_index.get(term, {})}"
                    )

            st.subheader("3. Matching Positions")

            if positions:
                for doc_id in sorted(positions):
                    filename = document_names[doc_id - 1]
                    occurrence_positions = positions[doc_id]
                    st.markdown(f"**Document {doc_id}: {filename}**")
                    st.write(
                        f"Number of occurrences: {len(occurrence_positions)}"
                    )
                    st.write(
                        f"Starting positions: {occurrence_positions}"
                    )
            else:
                st.info("No matching positions found.")

            st.subheader("4. Final Results")

            if results:
                st.success(f"{len(results)} matching document(s) found.")
                for doc_id in sorted(results):
                    filename = document_names[doc_id - 1]
                    occurrence_count = len(positions.get(doc_id, []))
                    st.markdown(f"**Document {doc_id}: {filename}**")
                    st.write(f"Phrase occurrences: {occurrence_count}")
            else:
                st.warning("No matching documents found.")

        else:

            st.warning("Please enter a phrase.")


# ==================================================
# 20. SOUNDEX INTERFACE
# ==================================================

elif model == "Soundex Search":

    st.header("Phonetic Search - Soundex")

    st.info(
        "Soundex finds terms with similar pronunciation "
        "by comparing their phonetic codes."
    )

    query = st.text_input(
        "Enter a Word",
       # placeholder="Robert"
    )

    if st.button("Search Soundex", type="primary"):

        if query.strip():

            raw_tokens = tokenize(query)
            original_word = (
                normalize_word(raw_tokens[0])
                if raw_tokens else ""
            )

            if original_word:

                query_code = soundex(original_word)

                st.subheader("1. Query Processing")

                st.write("Original Word:", query)

                st.write("Normalized Word:", original_word)

                st.write(
                    "Soundex Code:",
                    query_code
                )

                st.subheader(
                    "2. Phonetically Similar Original Terms"
                )

                matches = [
                    term for term in sorted(soundex_index)
                    if soundex(term) == query_code
                ]

                if matches:

                    soundex_rows = []

                    for term in matches:

                        soundex_rows.append({
                            "Original Term": term,
                            "Soundex Code": soundex(term),
                            "Posting List": soundex_index[term]
                        })

                    st.dataframe(
                        pd.DataFrame(soundex_rows),
                        use_container_width=True,
                        hide_index=True
                    )

                    similar_terms = [
                        term for term in matches
                        if term != original_word
                    ]

                    if similar_terms:
                        st.success(
                            "Different terms with the same Soundex code: "
                            + ", ".join(similar_terms)
                        )
                    else:
                        st.info(
                            "The query term exists, but no different term "
                            "with the same Soundex code was found."
                        )

                    matched_docs = set()

                    for term in matches:
                        matched_docs.update(soundex_index[term])

                    st.subheader(
                        "3. Retrieved Documents"
                    )

                    display_documents(matched_docs)

                else:

                    st.warning(
                        "No terms with the same Soundex code were found "
                        "in the original document vocabulary."
                    )

            else:

                st.warning("Please enter a valid word.")

        else:

            st.warning("Please enter a word.")


# ==================================================
# 21. SKIP POINTER INTERSECTION INTERFACE
# ==================================================

elif model == "Skip Pointer Intersection":

    st.header("Skip Pointer Intersection")

    st.info(
        "Compare the intersection of two posting lists "
        "with and without skip pointers."
    )

    col1, col2 = st.columns(2)

    with col1:

        query1 = st.text_input(
            "First Word"
        )

    with col2:

        query2 = st.text_input(
            "Second Word"
        )

    if st.button("Compare", type="primary"):

        terms1 = process_query(query1)

        terms2 = process_query(query2)

        if (
            len(terms1) == 1
            and len(terms2) == 1
        ):

            word1 = terms1[0]

            word2 = terms2[0]

            if (
                word1 in inverted_index
                and word2 in inverted_index
            ):

                a = inverted_index[word1]

                b = inverted_index[word2]

                st.subheader("1. Posting Lists")

                st.write(f"{word1}: {a}")

                st.write(f"{word2}: {b}")

                # Without Skip Pointers

                result1, count1, details1 = intersection(
                    a, b, False
                )

                # With Skip Pointers

                result2, count2, details2 = intersection(
                    a, b, True
                )

                st.divider()

                st.subheader(
                    "2. Without Skip Pointers"
                )

                st.write("Comparisons:")

                st.code(
                    " -> ".join(details1)
                )

                st.write(
                    "Common Documents:",
                    result1
                )

                st.write(
                    "Number of Comparisons:",
                    count1
                )

                st.divider()

                st.subheader(
                    "3. With Skip Pointers"
                )

                st.write("Comparisons:")

                st.code(
                    " -> ".join(details2)
                )

                st.write(
                    "Common Documents:",
                    result2
                )

                st.write(
                    "Number of Comparisons:",
                    count2
                )

                st.divider()

                st.subheader(
                    "4. Performance Comparison"
                )

                comparison_df = pd.DataFrame({
                    "Method": [
                        "Without Skip Pointers",
                        "With Skip Pointers"
                    ],
                    "Number of Comparisons": [
                        count1,
                        count2
                    ]
                })

                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning(
                    "One or both words were not found "
                    "in the Inverted Index."
                )

        else:

            st.warning(
                "Please enter two individual words."
            )


# ==================================================
# 22. FOOTER
# ==================================================

st.divider()

st.caption(
    "Search Engine Project | Information Retrieval"
)
