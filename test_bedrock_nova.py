import boto3
import json

#Création d’une session AWS (C’est comme dire :“Connecte-moi à AWS avec ce compte et cette région.
session = boto3.Session(
    profile_name="bedrock-dev",
    region_name="us-east-1"
)

#Création du client Bedrock: connexion entre Python et Amazon Bedrock
client = session.client("bedrock-runtime")

#Création du prompt:préparer la requête envoyée au LLM
body = {
    "messages": [
        {
            "role": "user", #ce message vient de l’utilisateur
            "content": [
                {
                    "text": "Bonjour, explique AWS Bedrock en une phrase simple."
                }
            ]
        }
    ],
    #configure le comportement du modèle
    "inferenceConfig": {
        "maxTokens": 200, #longueur maximale de la réponse
        "temperature": 0.2 #la créativité du modèle
    }
}

#Appel du modèle
response = client.invoke_model(
    modelId="amazon.nova-lite-v1:0",
    body=json.dumps(body), #Transforme le dictionnaire Python en JSON lisible par AWS
    contentType="application/json", 
    accept="application/json"
)

#Lecture de la réponse
result = json.loads(response["body"].read())
print(result["output"]["message"]["content"][0]["text"]) 