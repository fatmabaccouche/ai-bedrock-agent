import os
from dotenv import load_dotenv 

from langchain_aws import ChatBedrock #classe qui permet à LangChain de communiquer avec les modèles d'intelligence artificielle hébergés sur AWS Bedrock.
from langchain_community.utilities import SQLDatabase #classe qui établit la connexion entre LangChain et la base de données SQLite.
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent

load_dotenv()

#Initialisation du modèle AWS Bedrock
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_REGION"),
    model_kwargs={
        "maxTokens": 500,
        "temperature": 0.2
    }
)

# connexion entre LangChain et la base SQLite
db = SQLDatabase.from_uri("sqlite:///database/company.db")

toolkit = SQLDatabaseToolkit(db=db, llm=llm)
#récupère tous les outils SQL créés automatiquement par le SQLDatabaseToolkit.
tools = toolkit.get_tools()

#Création de l'agent IA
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