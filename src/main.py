from src.db.qdrant import client

def main():
    search_results = client.query_points(
                        collection_name="test_collection",
                        query=[0.2, 0.1, 0.9, 0.7],
                        with_payload=False,
                        limit=3
                      ).points
    print(search_results)

if __name__ == "__main__":
    main()
