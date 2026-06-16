import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock

load_dotenv()

llm = ChatBedrock(
    model_id=os.getenv("BEDROCK_MODEL_ID"),
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_REGION"),
    model_kwargs={
        "maxTokens": 200,
        "temperature": 0.2
    }
)

response = llm.invoke("Explique LangChain en une phrase simple.")

print(response.content)