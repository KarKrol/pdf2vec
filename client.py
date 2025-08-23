import argparse
from chromdb_handler import PDFSearchClient

def main():
    parser = argparse.ArgumentParser(description="PDF search engine")
    subparsers = parser.add_subparsers(dest="command")

    ingest_pdfs_parser = subparsers.add_parser("ingest-pdfs")
    ingest_pdfs_parser.add_argument(
        "pdfs",
        nargs="+",
        help="List of PDF files"
    )

    ingest_jsonl_parser = subparsers.add_parser("ingest-jsonl")
    ingest_jsonl_parser.add_argument("jsonl", help="Path to JSONL file")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query", help="Query string")
    search_parser.add_argument(
        "--no_results",
        type=int,
        default=5, 
        help="Number of results"
    )

    args = parser.parse_args()
    client = PDFSearchClient()

    if args.command == "ingest-pdfs":
        client.ingest_pdfs(args.pdfs)
    elif args.command == "ingest-jsonl":
        client.ingest_jsonl(args.jsonl)
    elif args.command == "search":
        results = client.search(args.query, n_results=args.no_results)
        for r in results:
            print(f"[{r['id']}] {r['metadata']} -> {r['document'][:200]}...")

if __name__ == "__main__":
    main()
