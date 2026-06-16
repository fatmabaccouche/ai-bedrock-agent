import boto3
import json

session = boto3.Session(
    profile_name="bedrock-dev",
    region_name="us-east-1"
)

client = session.client("bedrock-runtime")

body = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 150,
    "messages": [
        {
            "role": "user",
            "content": "Dis bonjour en une phrase."
        }
    ]
}

try:
    response = client.invoke_model(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    result = json.loads(response["body"].read())
    print(result["content"][0]["text"])

except Exception as e:
    print("Erreur :", e)