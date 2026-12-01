
from langchain.tools import tool
import requests

from bs4 import BeautifulSoup
from tavily import TavilyClient

import os
from dotenv import load_dotenv

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def web_search(query: str) -> str:
    """
    Perform a web search using Tavily API and return the top 5 results.
    """
    try:
        response = tavily.search(query, max_results=5)

        if response and response.get("results"):
            results = response["results"]

            output = []

            for i, result in enumerate(results, start=1):
                output.append(
                    f"""
Result {i}
Title: {result.get('title', 'N/A')}
URL: {result.get('url', 'N/A')}
Content: {result.get('content', 'N/A')}
"""
                )

            return "\n".join(output)

        else:
            return "No results found."

    except Exception as e:
        return f"An error occurred during the web search: {str(e)}"


# Execute the tool

"""
print(
    web_search.invoke({
        "query": "What is the latest news in AI Development?"
    })
)
"""




@tool
def web_scraper(url: str) -> str:
    """
    Scrape the content of a webpage given its URL.
    """
    try:
        response = requests.get(url)
        response.raise_for_status()  # Raise an error for bad responses

        soup = BeautifulSoup(response.text, 'html.parser')

        # Extract text from the webpage
        text_content = soup.get_text(separator='\n', strip=True)[:3000]  # Limit to first 3000 characters

        return text_content

    except requests.exceptions.RequestException as e:
        return f"An error occurred while fetching the URL: {str(e)}"

print(web_scraper.invoke({"url": "https://www.martechai.com/tags/ai-development.html"}))