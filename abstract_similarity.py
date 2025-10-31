import numpy as np
import sys
import json
import random
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sentence_transformers import SentenceTransformer, util
import tensorflow_hub as hub
import tensorflow as tf


# Load Universal Sentence Encoder
embed = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")

random.seed(42)
ABSTRACT_NUM = 100

# ========== MAIN FUNCTION ==========
def main(metadata, pos_papers_list):

    abstracts, pos_paper_abstracts, training_corpus = sampling(metadata, pos_papers_list)

    # --- Compute all similarity matrices ---
    print("Computing similarity matrices...")

    scores1 = upper_triangle_values(compute_e5_matrix(abstracts))
    scores2 = upper_triangle_values(compute_use_matrix(abstracts))
    scores3 = upper_triangle_values(compute_doc2vec_matrix(abstracts, training_corpus))
    scores4 = upper_triangle_values(compute_sbert_matrix(abstracts))

    pos_scores1 = upper_triangle_values(compute_e5_matrix(pos_paper_abstracts))
    pos_scores2 = upper_triangle_values(compute_use_matrix(pos_paper_abstracts))
    pos_scores3 = upper_triangle_values(compute_doc2vec_matrix(pos_paper_abstracts, training_corpus))
    pos_scores4 = upper_triangle_values(compute_sbert_matrix(pos_paper_abstracts))

    # --- Plot results ---
    model_scores = [
        (scores1, pos_scores1),
        (scores2, pos_scores2),
        (scores3, pos_scores3),
        (scores4, pos_scores4)
    ]
    model_names = ["E5", "USE", "Doc2Vec", "SBERT"]
    plot_multi_model_boxplot(model_scores, model_names)


# ========== SAMPLING ==========
def random_sample(metadata, pos_papers_list):
    with open(pos_papers_list, "r") as file:
        positive_papers = set(line.strip() for line in file)

    with open(metadata, 'r') as file:
        records = [json.loads(line) for line in file if not line.startswith("!")]

    # Separate positive vs general
    all_abstracts = [r.get("abstract", "") for r in records if r.get("abstract")]
    pos_abstracts = [r.get("abstract", "") for r in records if r.get("pmid", "") in positive_papers]
    
    # Randomly sample
    abstracts = random.sample(all_abstracts, ABSTRACT_NUM)
    pos_paper_abstracts = random.sample(pos_abstracts, ABSTRACT_NUM)
    training_corpus = random.sample(all_abstracts, 1000)

    return abstracts, pos_paper_abstracts, training_corpus

def sampling(metadata, pos_papers_list):

    # --- Read positive paper IDs ---
    with open(pos_papers_list, "r") as file:
        positive_papers = set(line.strip() for line in file)

    abstracts, pos_paper_abstracts, training_corpus = [], [], []
    counter = pos_paper_counter = training_counter = 0

    # --- Read metadata file ---
    with open(metadata, 'r') as file:
        for line in file:
            if not line.startswith("!"):
                record = json.loads(line)
                abstract = record.get("abstract", "")
                pmid = record.get("pmid", "")

                if counter < ABSTRACT_NUM:
                    abstracts.append(abstract)
                    counter += 1
                elif pmid in positive_papers and pos_paper_counter < ABSTRACT_NUM:
                    pos_paper_abstracts.append(abstract)
                    pos_paper_counter += 1
                elif training_counter < 1000:
                    training_corpus.append(abstract)
                    training_counter += 1

                if counter >= ABSTRACT_NUM and pos_paper_counter >= ABSTRACT_NUM and training_counter >= 1000:
                    break
                
    return abstracts, pos_paper_abstracts, training_corpus

# ========== SIMILARITY MATRIX FUNCTIONS ==========

def compute_e5_matrix(abstracts):
    """Compute cosine similarity matrix using E5 embedding."""
    model = SentenceTransformer('intfloat/e5-base-v2')
    embeddings = model.encode(abstracts, convert_to_tensor=True)
    return util.cos_sim(embeddings, embeddings).cpu().numpy()

def compute_use_matrix(abstracts):
    """Compute cosine similarity matrix using Universal Sentence Encoder embeddings."""
    embeddings = np.array(embed(abstracts))
    return cosine_similarity(embeddings)

def compute_sbert_matrix(abstracts):
    """Compute cosine similarity matrix using SBERT embeddings."""
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(abstracts, convert_to_tensor=True)
    return util.cos_sim(embeddings, embeddings).cpu().numpy()

def compute_doc2vec_matrix(abstracts, corpus):
    """Compute cosine similarity matrix using Doc2Vec embeddings."""
    tagged_data = [TaggedDocument(words=doc.split(), tags=[str(i)]) for i, doc in enumerate(corpus)]
    model = Doc2Vec(vector_size=100, window=5, min_count=1, workers=4, epochs=40)
    model.build_vocab(tagged_data)
    model.train(tagged_data, total_examples=model.corpus_count, epochs=model.epochs)

    vectors = np.array([model.infer_vector(a.split()) for a in abstracts])
    return cosine_similarity(vectors)


# ========== UTILITY FUNCTIONS ==========

def upper_triangle_values(matrix):
    """Return upper-triangle (non-duplicate) values from a symmetric similarity matrix."""
    n = matrix.shape[0]
    return matrix[np.triu_indices(n, k=1)]


def plot_multi_model_boxplot(model_scores, model_names):
    """Plot boxplots comparing 'All Abstracts' vs 'Positive Papers' for multiple models."""
    plt.figure(figsize=(10, 6))
    data = []
    labels = []

    for name, (all_scores, pos_scores) in zip(model_names, model_scores):
        data.extend([all_scores, pos_scores])
        labels.extend([f"{name} (All)", f"{name} (Positive)"])

    plt.boxplot(data, labels=labels, patch_artist=True)
    plt.ylabel("Similarity")
    plt.title("Abstract Similarity Comparison Across Models")
    plt.xticks(rotation=25, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("abstract_similarity_boxplot.png", dpi=300, bbox_inches='tight')


# ========== ENTRY POINT ==========
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python full_analysis.py <metadata.json> <positive_papers.txt>")
        sys.exit(1)
    metadata_file = sys.argv[1]
    pos_papers_list = sys.argv[2]
    main(metadata_file, pos_papers_list)
