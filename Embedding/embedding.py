import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def find_closest(query, sentences):
    query_embeddings = model.encode(query)
    embeddings = model.encode(sentences)

    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embeddings).item()

        if similarity > closest_score:
            closest_index = index
            closest_score = similarity 

    return sentences[closest_index] 
    


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    query = "I am feeling great today!"
    
    query_embeddings = model.encode(query)
    embeddings = model.encode(sentences)

    results = util.semantic_search(query_embeddings, embeddings, top_k=2)
    print(results)


if __name__ == "__main__":
    main()
