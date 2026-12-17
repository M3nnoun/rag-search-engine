import argparse
from lib.semantic_search import (embed_text,verify_embeddings,embed_query_text,semantic_search,
                                 chunk_text_fixed,semantic_chunk_command,embed_chunks_command,
                                 semantic_search_command)

def main() -> None:
    # Fix: describe this CLI as the semantic search CLI.
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("verify", help="verify the model loading")
    embed_parser = subparsers.add_parser("embed", help="embed a text")
    embed_parser.add_argument("text", type=str, help="the text to embed")
    embed_query_parser = subparsers.add_parser("embed-query", help="embed a text")
    embed_query_parser.add_argument("query", type=str, help="the text to embed")
    search_parser = subparsers.add_parser("search", help="embed a text")
    search_parser.add_argument("query", type=str, help="the text to embed")
    search_parser.add_argument("limit", type=float, nargs="?", default=5, help="Tunable BM25 K1 parameter")
    chunk_parser = subparsers.add_parser("chunk", help="enter the text u want to chunks")
    chunk_parser.add_argument("text", type=str, help="the text to chunk")
    chunk_parser.add_argument("chunk_size", type=int, nargs="?", default=200, help="Tunable BM25 K1 parameter")
    chunk_parser.add_argument("overlap", type=int, nargs="?", default=20, help="overlap size between chunks")
    semantic_chunk_parser = subparsers.add_parser("semantic-chunk", help="enter the text u want to chunks")
    semantic_chunk_parser.add_argument("text", type=str, help="the text to chunk")
    semantic_chunk_parser.add_argument("chunk_size", type=int, nargs="?", default=200, help="Tunable BM25 K1 parameter")
    semantic_chunk_parser.add_argument("overlap", type=int, nargs="?", default=20, help="overlap size between chunks")
    semantic_chunk_parser = subparsers.add_parser("build-chunks", help="enter the text u want to chunks")
    semantic_search_parser = subparsers.add_parser("semantic-search", help="enter the text u want to chunks")
    semantic_search_parser.add_argument("query", type=str, help="the text to search")
    semantic_search_parser.add_argument("limit", type=int, nargs="?", default=5, help="return the top n results")

    args = parser.parse_args()
    match args.command:
        case "semantic-search":
            semantic_search_command(args.query, limit=args.limit)
        case "build-chunks":
            embed_chunks_command()
        case "semantic-chunk":
            semantic_chunk_command(args.text,  args.chunk_size,args.overlap)
        case "chunk":
            print(f"Chunking {len(args.text)} characters")
            for i,chunk in enumerate(chunk_text_fixed(args.text,  args.chunk_size,args.overlap)):
                print(f"{i}. {chunk}")
        case "search":
            semantic_search(args.query,limit=args.limit)
        case "embed-query":
            embed_query_text(args.query)
        case "embed":
            embed_text(args.text)
        case "verify":
            verify_embeddings()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
