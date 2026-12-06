import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

print("API key exists:", bool(api_key))

client = TavilyClient(api_key=api_key)

try:
    response = client.search(
        query="latest stable Python version",
        search_depth="basic",
        max_results=3
    )

    print(response)

except Exception as e:
    print("Erreur exacte :", repr(e))