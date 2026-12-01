from agents import build_search_agent, build_scraper_agent, writer_chain, critic_prompt

def run_research_pipeline(topic: str):
    # Step 1: Build the agents
    search_agent = build_search_agent()
    scraper_agent = build_scraper_agent()

    # Step 2: Perform web search
    search_results = search_agent.invoke({"query": topic})
    
    # Step 3: Scrape content from the top search result
    if "URL:" in search_results:
        first_result_url = search_results.split("URL:")[1].split("\n")[0].strip()
        scraped_content = scraper_agent.invoke({"url": first_result_url})
    else:
        scraped_content = "No valid URL found in search results."

    # Step 4: Generate research report
    research_info = f"Search Results:\n{search_results}\n\nScraped Content:\n{scraped_content}"
    report = writer_chain.invoke({
        "topic": topic,
        "research_info": research_info
    })

    # Step 5: Critique the report
    critique = critic_prompt.invoke({
        "report": report
    })

    return {
        "report": report,
        "critique": critique
    }