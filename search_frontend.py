from flask import Flask, request, jsonify
from collections import Counter, defaultdict
import math
import pickle
import re
import os
from google.cloud import storage
from contextlib import closing

# Import the immutable class provided by the staff
import inverted_index_gcp as index_storage
from inverted_index_gcp import InvertedIndex, MultiFileReader


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)


app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

# ==============================================================================
# 1. CONSTANTS & CONFIG
# ==============================================================================
# Cloud configuration comes from the environment; use Application Default
# Credentials (ADC) and grant the runtime read access to the bucket.
BUCKET_NAME = os.environ.get("IR_GCS_BUCKET")
if not BUCKET_NAME:
    raise RuntimeError("Set the IR_GCS_BUCKET environment variable before starting the server.")

# The course-provided index module has its own project setting. Override
# it with the runtime's project instead of using a developer's project ID.
GCP_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT")
index_storage.PROJECT_ID = GCP_PROJECT

# Corpus size (Approximate number of docs in English Wikipedia)
N_CORPUS = 6348910

# Size of a single posting tuple in Assignment 3 (4 bytes ID + 2 bytes TF)
TUPLE_SIZE = 6

# ==============================================================================
# 2. TOKENIZATION LOGIC
# ==============================================================================
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)
STOPWORDS = frozenset([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what',
    'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is',
    'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
    'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
    'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
    'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
    'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
    'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't',
    'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll',
    'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn',
    "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
    'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't",
    'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't",
    'category', 'references', 'also', 'external', 'links', 'coronawarning',
    'wikipedia', 'google', 'facebook', 'twitter'
])


def tokenize(text):
    return [token.group() for token in RE_WORD.finditer(text.lower()) if token.group() not in STOPWORDS]


# ==============================================================================
# 3. HELPER FUNCTIONS (Reading from GCS)
# ==============================================================================

def get_posting_list(inverted_index, w):
    """
    Reads a posting list from the bucket using the immutable MultiFileReader.
    """
    if w not in inverted_index.posting_locs:
        return []

    # 1. Handle Tuple vs List (Assignment 3 Optimization)
    posting_locs = inverted_index.posting_locs[w]
    if isinstance(posting_locs, tuple):
        posting_locs = [posting_locs]

    # 2. Read using the imported class
    # חובה לשלוח את שם התיקייה (postings_gcp) ואת שם הבאקט!
    try:
        reader = MultiFileReader("postings_gcp", BUCKET_NAME)
    except TypeError:
        # אופציה ב': אם במקרה החתימה שונה (fallback)
        reader = MultiFileReader()

    with closing(reader) as reader:
        # Calculate bytes to read (df * 6 bytes per tuple)
        n_bytes = inverted_index.df[w] * TUPLE_SIZE

        try:
            # We try to pass the list of locations and total bytes
            b = reader.read(posting_locs, n_bytes)
        except TypeError:
            b = reader.read(posting_locs)

        # 3. Decode Bytes (Big Endian: 4 bytes ID, 2 bytes TF)
        posting_list = []
        for i in range(inverted_index.df[w]):
            chunk = b[i * TUPLE_SIZE: (i + 1) * TUPLE_SIZE]
            doc_id = int.from_bytes(chunk[0:4], 'big')
            tf = int.from_bytes(chunk[4:6], 'big')
            posting_list.append((doc_id, tf))

        return posting_list


def load_pickle_from_bucket(bucket_name, file_name):
    client = storage.Client(project=GCP_PROJECT)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(file_name)
    return pickle.loads(blob.download_as_string())

try:
    pagerank = load_pickle_from_bucket(BUCKET_NAME, "pagerank.pkl")
except Exception as e:
    print(f"Warning: Could not load pagerank. Error: {e}")
    pagerank = {}
# ==============================================================================
# 4. SERVER SETUP & LOADING
# ==============================================================================
print("Loading Index and Dictionaries...")

# 1. Load Body Index
try:
    # We load the index using the class method.
    # Assumes 'index.pkl' is inside 'postings_gcp' folder or root.
    # Adjust "postings_gcp" if your pkl is in the root.
    index_body = InvertedIndex.read_index("postings_gcp", "index", BUCKET_NAME)
except Exception as e:
    print(f"Warning: Could not load index_body. Error: {e}")
    index_body = None

# 2. Load Title Dictionary
try:
    id2title = load_pickle_from_bucket(BUCKET_NAME, "id2title.pkl")
except Exception as e:
    print(f"Warning: Could not load id2title. Error: {e}")
    id2title = {}

# 3. Load Document Norms
try:
    doc_norms = load_pickle_from_bucket(BUCKET_NAME, "doc_norms.pkl")
except Exception as e:
    print(f"Warning: Could not load doc_norms. Error: {e}")
    doc_norms = {}

print("Server is ready.")


# ==============================================================================
# 5. SEARCH ENDPOINT
# ==============================================================================
@app.route("/search")
def search():
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)

    query_tokens = tokenize(query)
    query_term_counts = Counter(query_tokens)

    body_scores = Counter()
    title_scores = Counter()

    if index_body:
        for term, q_tf in query_term_counts.items():
            if term in index_body.df:
                # Body Scoring (TF-IDF)
                df = index_body.df[term]
                idf = math.log(N_CORPUS / df, 10)
                w_iq = q_tf * idf

                posting_list = get_posting_list(index_body, term)
                for doc_id, d_tf in posting_list:
                    w_ij = d_tf * idf
                    body_scores[doc_id] += (w_iq * w_ij)

                # Title Boost (Simple Binary Match)
                # Checking if the query term appears in titles of candidates
                for doc_id in body_scores.keys():
                    title = id2title.get(doc_id, "").lower()
                    if term in title:
                        title_scores[doc_id] += 1

    final_results = []
    for doc_id, b_score in body_scores.items():
        # Normalization
        norm = doc_norms.get(doc_id, 1)
        normalized_body = b_score / norm

        # Combining scores: Body (0.5) + Title (0.4) + PageRank (0.1)
        t_score = title_scores.get(doc_id, 0)
        p_rank = math.log(pagerank.get(doc_id, 1) + 1, 10)

        # Weights can be tuned.
        combined_score = (normalized_body * 0.5) + (t_score * 0.4) + (p_rank * 0.1)
        final_results.append((doc_id, combined_score))

    final_results.sort(key=lambda x: x[1], reverse=True)
    res = [(str(doc_id), id2title.get(doc_id, str(doc_id))) for doc_id, score in final_results[:100]]

    return jsonify(res)


def run(**options):
    app.run(**options)

if __name__ == '__main__':
    app.run(
        host=os.environ.get("IR_HOST", "127.0.0.1"),
        port=int(os.environ.get("IR_PORT", "8080")),
        debug=os.environ.get("IR_DEBUG", "").lower() in {"1", "true", "yes"},
    )
