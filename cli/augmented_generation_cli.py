import argparse
from lib.augmented_generation import augmente_genrate

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    citations_parser = subparsers.add_parser(
        "citations", help="Perform RAG (search + generate answer)"
    )
    citations_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            augmente_genrate(query,False)
        case "citations":
            query = args.query
            augmente_genrate(query,True)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
