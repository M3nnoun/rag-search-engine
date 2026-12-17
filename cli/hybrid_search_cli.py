import argparse
from lib.hybrid_search import normalize_command,hybrid_search_command,rrf_search_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparser = parser.add_subparsers(dest="command", help="Available commands")
    #normalize command 'normalize' take a list of float numbers and return a list of normalized numbers
    normalize_parser = subparser.add_parser("normalize", help="Normalize a list of float numbers")
    normalize_parser.add_argument("numbers", nargs="+", type=float, help="List of float numbers to normalize")
    #hybrid search command 'hybrid_search' take a query and an alpha value and return a list of results
    hybrid_search_parser = subparser.add_parser("hybrid_search", help="Perform hybrid search with a query and alpha value")
    hybrid_search_parser.add_argument("query", type=str, help="Search query")
    hybrid_search_parser.add_argument("alpha", type=float,default=0.5, help="Alpha value for weighting BM25 and semantic scores (0 <= alpha <= 1)")
    hybrid_search_parser.add_argument("limit", type=int, nargs="?", default=5, help="Limit the number of results returned (default: 5)")
    rrf_search_parser = subparser.add_parser("rrf-search", help="Perform RRF hybrid search with a query and k value")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("k", type=int, default=60, help="RRF parameter (default: 60)")
    rrf_search_parser.add_argument("limit", type=int, nargs="?", default=10, help="Limit the number of results returned (default: 10)")
    rrf_search_parser.add_argument("--enhance",type=str,choices=["spell","rewrite","expand"],help="Query enhancement method",)
    rrf_search_parser.add_argument("--rerank-method",type=str,help="Reranking using llm method",choices=["individual","batch","cross_encoder"])
    args = parser.parse_args()

    match args.command:
        case "hybrid_search":
            hybrid_search_command(args.query, args.alpha, args.limit )
        case "normalize":
            print(args.numbers)
            print(normalize_command(args.numbers))
        case "rrf-search":
            rrf_search_command(args.query, args.k, args.limit, args.enhance, args.rerank_method)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
