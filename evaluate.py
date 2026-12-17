import json

from cli.lib.search_utils import DATA_PATH, loud_data
from cli.lib.hybrid_search import HybridSearch


def evaluate(limit):
    hybrid_search = HybridSearch(documents=loud_data(DATA_PATH))
    with open("data/golden_dataset.json", "r", encoding="utf-8") as file:
        test_cases = json.load(file)["test_cases"]

    final_results = []
    for test_case in test_cases:
        query = test_case["query"]
        relevant_docs = test_case["relevant_docs"]
        results = hybrid_search.rrf_search(query, k=60, limit=limit)
        results_titles = [doc[1]["title"] for doc in results]

        retrieved_titles = {doc for doc in results_titles}
        relevant_titles = {doc for doc in relevant_docs}
        precision_at_k = len(retrieved_titles & relevant_titles) / len(retrieved_titles)
        recall_at_k = len(retrieved_titles & relevant_titles) / len(relevant_titles)
        f1=(2 * (precision_at_k * recall_at_k) / (precision_at_k + recall_at_k))
        final_results.append(
            {
                "query": query,
                "relevant_docs": relevant_docs,
                "results_titles": results_titles,
                "precision": precision_at_k,
                "recall_at_k":recall_at_k,
                "f1":f1,
            }
        )

    return final_results


def print_results(final_results, limit):
    print(f"K = {limit}")
    for r in final_results:
        print(f"- Query: {r['query']}")
        print(f"- Precision@{limit}: {r['precision']}")
        print(f"- Recall@{limit}: {r['recall_at_k']}")
        print(f"- F1 Score: {r['f1']}")
        print(f"- Retrieved: {",".join(r['relevant_docs'])}")
        print(f"- Relevant: {",".join(r['results_titles'])}")
