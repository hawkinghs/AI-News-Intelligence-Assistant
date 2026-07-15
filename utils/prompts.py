from langchain_core.prompts import PromptTemplate

SUMMARY_PROMPT = PromptTemplate.from_template("Summarize:\n{text}")
SENTIMENT_PROMPT = PromptTemplate.from_template("Analyze sentiment:\n{text}")
KEYWORD_PROMPT = PromptTemplate.from_template("Extract keywords:\n{text}")
ENTITY_PROMPT = PromptTemplate.from_template("Extract named entities:\n{text}")