
import os
from datetime import datetime
import boto3


def init_dynamodb():
    """Initialise la connexion DynamoDB."""
    session = boto3.Session(
        profile_name=os.getenv("AWS_PROFILE"),
        region_name=os.getenv("AWS_DYNAMODB_REGION"),
    )
    dynamodb = session.resource("dynamodb")
    table = dynamodb.Table(os.getenv("DYNAMODB_TABLE"))
    return table


def save_user_memory(table, user_id: str, preference: str) -> str:
    try:
        table.put_item(
            Item={
                "user_id": user_id,
                "preference": preference,
                "updated_at": datetime.now().isoformat(),
            }
        )
        return "Préférence sauvegardée."
    except Exception as e:
        return f"Erreur DynamoDB : {e}"


def load_user_memory(table, user_id: str) -> str:
    try:
        response = table.get_item(Key={"user_id": user_id})
        item = response.get("Item")
        if not item:
            return "Aucune préférence."
        return item["preference"]
    except Exception as e:
        return f"Erreur lecture : {e}"