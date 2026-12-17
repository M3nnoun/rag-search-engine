import argparse
from lib.keyword_search import find_movies ,build_command,get_tf_command,get_idf_command,get_tf_idf_command,bm25_idf_command,bm25_tf_command,search_command,BM25_K1,BM25_B

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    build_parser = subparsers.add_parser("build", help="Search movies using keywords")
    tf_parser = subparsers.add_parser("tf", help="Search movies using keywords")
    tf_parser.add_argument("term", type=str, help="term")
    tf_parser.add_argument("doc_id", type=int, help="document id")
    idf_parser = subparsers.add_parser("idf", help="Search movies using keywords")
    idf_parser.add_argument("term", type=str, help="term")
    tf_idf_parser = subparsers.add_parser("tf-idf", help="Search movies using keywords")
    tf_idf_parser.add_argument("term", type=str, help="term")
    tf_idf_parser.add_argument("doc_id", type=int, help="document id")
    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Search movies using keywords")
    bm25_idf_parser.add_argument("term", type=str, help="term")
    ##BM25-TF
    bm25_tf_parser = subparsers.add_parser(
    "bm25tf", help="Get BM25 TF score for a given document ID and term"
)
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
    "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
    )
    bm25search_parser = subparsers.add_parser(
    "bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("limit", type=int,nargs="?", default=5, help="Search query")
    args = parser.parse_args()
    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            movies=find_movies(args.query)
            if movies:
                print(movies)
                # for i,movie in enumerate(movies[:5]):
                #     print(f"{i+1}. {movie['title']} {movie['id']}")
            else:
                print("we dont find any movies ....")
        case "build":
            build_command()
        case "tf":
            print(get_tf_command(args.doc_id,args.term))
        case 'idf':
            print(print(f"Inverse document frequency of '{args.term}': {get_idf_command(args.term):.2f}"))
        case 'tf-idf':
            print(f"Inverse document frequency of '{args.term}': {get_tf_idf_command(args.doc_id,args.term):.2f}")
        case 'bm25idf':
            print(print(f"Inverse document frequency of '{args.term}': {bm25_idf_command(args.term):.2f}"))
        case 'bm25tf':
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_tf_command(args.doc_id,args.term,args.k1,args.b):.2f}")
        case 'bm25search':
            ## get the search results:
            results = search_command(args.query, args.limit)

            for index, result in enumerate(search_command(args.query, args.limit)):
                print(f"{index}. {result['title']} - Score: {result['score']} - ID: {result['doc_id']}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
