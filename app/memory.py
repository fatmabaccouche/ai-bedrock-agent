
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
        # update_item (et non put_item) pour ne pas ecraser les autres
        # attributs de l'item (ex: password_hash/salt d'un compte utilisateur
        # partageant la meme table AgentUserMemory).
        table.update_item(
            Key={"user_id": user_id},
            UpdateExpression="SET preference = :p, updated_at = :now",
            ExpressionAttributeValues={
                ":p": preference,
                ":now": datetime.now().isoformat(),
            },
        )
        return "Préférence sauvegardée."
    except Exception as e:
        return f"Erreur DynamoDB : {e}"


def load_user_memory(table, user_id: str) -> str:
    try:
        response = table.get_item(Key={"user_id": user_id})
        item = response.get("Item")
        # item peut exister sans "preference" : un compte cree via
        # register_user (app/auth.py) partage cette meme table mais n'a
        # jamais appele save_user_memory.
        if not item or "preference" not in item:
            return "Aucune préférence."
        return item["preference"]
    except Exception as e:
        return f"Erreur lecture : {e}"