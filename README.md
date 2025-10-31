# Abstract Similarity

This program compares four different semantic similarity embeddings using a cosine similarity model. 100 abstracts are collected from the metadata, then we collect another 100 abstracts which appear on the positive papers list. Similarity between each pair of two papers in each set is computed, then the program visualizes this info with a boxplot, such that we can compare the similarity score between all and positive papers for each embedding. 

### Embeddings: 

E5: https://huggingface.co/intfloat/e5-base-v2  
USE, Doc2Vec, SBERT: https://www.geeksforgeeks.org/nlp/different-techniques-for-sentence-semantic-similarity-in-nlp/  

### Input:

This program takes two files as input: 

1. a metadata file in `.jsonl` format
2. a `.txt` file listing positive papers

### Output:

A bar chart as a `.png` file is outputted to the active directory.


### Usage: 
```
python abstract_similarity.py <metadata> <pos_papers_list>
```