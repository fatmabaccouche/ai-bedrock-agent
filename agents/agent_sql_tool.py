import os
from dotenv import load_dotenv

from langchain_aws import ChatBedrock
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent

load_dotenv()

llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_REGION"),
    model_kwargs={
        "maxTokens": 500,
        "temperature": 0.2
    }
)

db = SQLDatabase.from_uri("sqlite:///database/company.db")

toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()

agent = create_agent(
    model=llm,
    tools=tools
)

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Quel est le salaire de Fatma ?"
        }
    ]
})

print(response["messages"][-1].content)