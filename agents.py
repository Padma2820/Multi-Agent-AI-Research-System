from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StructuredOutputParser

from tools import web_search, web_scraper
import os
from dotenv import load_dotenv
load_dotenv()

llm = ChatMistralAI(
    model="mistral-7b-instruct-v0.1",
    api_key=os.getenv("MISTRAL_API_KEY"),
    temperature=0.7,
    max_tokens=512,
    top_p=0.9,

)

#First Agent: Web Search Agent

def build_search_agent():
    
    search_agent = create_agent(
        llm=llm,
        tools=[web_search],
        
    )

    return search_agent

#Second Agent: Web Scraper Agent

def build_scraper_agent():

    scraper_agent = create_agent(
        llm=llm,
        tools=[web_scraper],
       
    )

    return scraper_agent

#Writer chain

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that can write articles based on the information provided."),
    ("""human", "You will receive information from the web search and web scraper agents.Write a detailed research report on below topic.

    Topic:{topic}
    Reseaerch Information:{research_info}
    Structure the report with an introduction, main body, and conclusion. Ensure the content is well-organized, informative, and free of plagiarism. Use the information provided to support your writing. If any information is missing or unclear, make reasonable assumptions based on the context. The report should be comprehensive and provide valuable insights on the topic.
"""),
    
])

writer_chain = writer_prompt | llm | StructuredOutputParser()

#critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that can critique and improve research reports."),
    ("""human", "You will receive a research report and you need to critique it and provide suggestions for improvement."
    Ensure the critique is constructive, specific, and actionable. Focus on areas such as clarity, coherence, depth of analysis, and overall quality of the report. Provide detailed feedback and recommendations for enhancing the content, structure, and presentation of the report.
    Report:{report}
    Respond in this exact format:
    Critique:
    Score (1-10):
    Suggestions for Improvement:

    """),
    
    
])
critic_chain = critic_prompt | llm | StructuredOutputParser()