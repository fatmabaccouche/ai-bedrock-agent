import boto3
import json

session = boto3.Session(
    profile_name="bedrock-dev",
    region_name="us-east-1"
)

client = session.client("bedrock-runtime")

body = {
    "prompt": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>Bonjour en une phrase<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
    "max_gen_len": 100,
    "temperature": 0.2
}

try:
    response = client.invoke_model(
        modelId="meta.llama3-8b-instruct-v1:0",
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    result = json.loads(response["body"].read())
    print(result["generation"])

except Exception as e:
    print("Erreur :", e)
    