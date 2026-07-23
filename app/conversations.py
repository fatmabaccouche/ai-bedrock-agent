import os
import json
import uuid
import boto3
from datetime import datetime


# ==========================
# INIT DYNAMODB
# ==========================

def init_conversations_table():
    """Initialise la connexion à la table agent-ia-conversations."""
    session = boto3.Session(
        profile_name=os.getenv("AWS_PROFILE"),
        region_name=os.getenv("AWS_CONVERSATIONS_REGION", "us-east-1"),
    )
    dynamodb = session.resource("dynamodb")
    return dynamodb.Table("agent-ia-conversations")


# ==========================
# CRUD CONVERSATIONS
# ==========================

def create_conversation(table, user_id: str, thread_id: str) -> dict:
    """Crée une nouvelle conversation."""
    now = datetime.now().isoformat()
    item = {
        "thread_id": thread_id,
        "user_id": user_id,
        "title": "New conversation",
        "created_at": now,
        "updated_at": now,
        "is_favorite": False,
        "messages": [],
    }
    try:
        table.put_item(Item=item)
    except Exception as e:
        print(f"Erreur create_conversation : {e}")
    return item


def get_conversation(table, thread_id: str) -> dict:
    """Récupère une conversation par son ID."""
    try:
        response = table.get_item(Key={"thread_id": thread_id})
        return response.get("Item")
    except Exception:
        return None


def list_conversations(table, user_id: str) -> list:
    """Liste les conversations non archivees d'un utilisateur."""
    try:
        response = table.scan(
            FilterExpression=(
                "user_id = :uid AND "
                "(attribute_not_exists(is_archived) OR is_archived = :false)"
            ),
            ExpressionAttributeValues={":uid": user_id, ":false": False},
        )
        items = response.get("Items", [])
        # Tri par date de mise à jour décroissante
        items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return items
    except Exception:
        return []


def save_messages(table, thread_id: str, messages: list):
    """Sauvegarde les messages d'une conversation."""
    try:
        table.update_item(
            Key={"thread_id": thread_id},
            UpdateExpression="SET messages = :msgs, updated_at = :now",
            ExpressionAttributeValues={
                ":msgs": messages,
                ":now": datetime.now().isoformat(),
            },
        )
    except Exception as e:
        print(f"Erreur save_messages : {e}")


def update_title(table, thread_id: str, title: str):
    """Met à jour le titre d'une conversation."""
    try:
        table.update_item(
            Key={"thread_id": thread_id},
            UpdateExpression="SET title = :t, updated_at = :now",
            ExpressionAttributeValues={
                ":t": title,
                ":now": datetime.now().isoformat(),
            },
        )
    except Exception as e:
        print(f"Erreur update_title : {e}")


def toggle_favorite(table, thread_id: str, is_favorite: bool):
    """Toggle le favori d'une conversation."""
    try:
        table.update_item(
            Key={"thread_id": thread_id},
            UpdateExpression="SET is_favorite = :fav, updated_at = :now",
            ExpressionAttributeValues={
                ":fav": is_favorite,
                ":now": datetime.now().isoformat(),
            },
        )
    except Exception as e:
        print(f"Erreur toggle_favorite : {e}")


def archive_conversation(table, thread_id: str) -> bool:
    """Masque une conversation de la liste (soft delete via UpdateItem).

    Utilise UpdateItem plutot qu'un vrai DeleteItem : certains comptes
    (ex. stagiaires) ont un deny IAM explicite sur dynamodb:DeleteItem,
    et cette approche ne perd jamais de donnees.
    """
    try:
        table.update_item(
            Key={"thread_id": thread_id},
            UpdateExpression="SET is_archived = :a, updated_at = :now",
            ExpressionAttributeValues={
                ":a": True,
                ":now": datetime.now().isoformat(),
            },
        )
        return True
    except Exception as e:
        print(f"Erreur archive_conversation : {e}")
        return False


def rename_conversation(table, thread_id: str, new_title: str):
    """Renomme une conversation."""
    update_title(table, thread_id, new_title)


# ==========================
# PARTAGE PUBLIC
# ==========================

def enable_sharing(table, thread_id: str) -> str:
    """Active le partage public d'une conversation et retourne son share_id."""
    share_id = str(uuid.uuid4())
    try:
        table.update_item(
            Key={"thread_id": thread_id},
            UpdateExpression="SET is_shared = :s, share_id = :sid, updated_at = :now",
            ExpressionAttributeValues={
                ":s": True,
                ":sid": share_id,
                ":now": datetime.now().isoformat(),
            },
        )
        return share_id
    except Exception as e:
        print(f"Erreur enable_sharing : {e}")
        return None


def get_shared_conversation(table, share_id: str) -> dict:
    """Récupère une conversation partagée publiquement via son share_id."""
    try:
        response = table.scan(
            FilterExpression="share_id = :sid AND is_shared = :s",
            ExpressionAttributeValues={":sid": share_id, ":s": True},
        )
        items = response.get("Items", [])
        return items[0] if items else None
    except Exception:
        return None


# ==========================
# GENERATION DU TITRE
# ==========================

def generate_title(question: str, llm) -> str:
    """Génère un titre court (4-5 mots) à partir de la première question."""
    try:
        from langchain_core.messages import HumanMessage
        prompt = (
            f"Génère un titre de 4 à 5 mots maximum pour une conversation "
            f"qui commence par cette question : '{question}'. "
            f"Réponds UNIQUEMENT avec le titre, sans guillemets, "
            f"sans ponctuation finale, sans explication."
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        title = response.content.strip()
        # Nettoyer le titre
        title = title.replace('"', '').replace("'", '').strip()
        if len(title) > 60:
            title = title[:57] + "..."
        return title if title else "New conversation"
    except Exception:
        # Fallback : prendre les premiers mots de la question
        words = question.split()[:5]
        return " ".join(words)


# ==========================
# EXPORT
# ==========================

def export_conversation_markdown(conversation: dict) -> str:
    """Exporte une conversation en Markdown."""
    title = conversation.get("title", "Conversation")
    created = conversation.get("created_at", "")[:10]
    messages = conversation.get("messages", [])

    md = f"# {title}\n\n"
    md += f"**Date** : {created}\n\n"
    md += "---\n\n"

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            md += f"**Vous** : {content}\n\n"
        else:
            md += f"**Agent** : {content}\n\n"
        md += "---\n\n"

    return md


def export_conversation_txt(conversation: dict) -> str:
    """Exporte une conversation en texte plain."""
    title = conversation.get("title", "Conversation")
    messages = conversation.get("messages", [])

    txt = f"{title}\n{'=' * len(title)}\n\n"

    for msg in messages:
        role = "Vous" if msg.get("role") == "user" else "Agent"
        content = msg.get("content", "")
        txt += f"{role} : {content}\n\n"

    return txt


def group_by_date(conversations: list) -> dict:
    """Groupe les conversations par date (Aujourd'hui, Hier, Cette semaine, Plus ancien)."""
    from datetime import datetime, timedelta

    now = datetime.now()
    today = now.date()
    yesterday = (now - timedelta(days=1)).date()
    week_ago = (now - timedelta(days=7)).date()

    groups = {
        "Favorites": [],
        "Today": [],
        "Yesterday": [],
        "This week": [],
        "Older": [],
    }

    for conv in conversations:
        updated = conv.get("updated_at", "")[:10]
        try:
            conv_date = datetime.strptime(updated, "%Y-%m-%d").date()
        except Exception:
            conv_date = today

        if conv.get("is_favorite"):
            groups["Favorites"].append(conv)
        elif conv_date == today:
            groups["Today"].append(conv)
        elif conv_date == yesterday:
            groups["Yesterday"].append(conv)
        elif conv_date >= week_ago:
            groups["This week"].append(conv)
        else:
            groups["Older"].append(conv)

    return groups