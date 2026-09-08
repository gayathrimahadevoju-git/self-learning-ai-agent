import os
import re
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import deque
from pypdf import PdfReader
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from winotify import Notification


from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from groq import Groq
from mem0 import Memory

from tools import calculator, get_current_time
from ddgs import DDGS
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

MODEL = "openai/gpt-oss-20b"
USER_ID = "gayathri"
# ============================================================
# CURRENT PDF MEMORY
# ============================================================

current_pdf_text = ""
current_pdf_path = ""

# ============================================================
# GROQ
# ============================================================

client = Groq(
    api_key=GROQ_API_KEY
)


def ask_groq(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful personal AI assistant. "
                    "Answer clearly, naturally and concisely."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=700
    )

    return response.choices[0].message.content.strip()
# ============================================================
# PDF / DOCUMENT RAG
# ============================================================

current_pdf_text = ""
current_pdf_path = ""

PDF_COLLECTION = "gayathri_documents"


def chunk_text(
    text,
    chunk_size=1200,
    overlap=200
):
    """
    Split document text into overlapping chunks.
    """

    text = (text or "").strip()

    if not text:
        return []

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = end - overlap

    return chunks


def get_document_embedding(text):
    """
    Create an embedding using Ollama nomic-embed-text.
    """

    response = ollama.embeddings(
        model="nomic-embed-text:latest",
        prompt=text
    )

    return response["embedding"]


def read_pdf(file_path):
    """
    Read a PDF, store its text, split it into chunks,
    and store the chunks in the document RAG database.
    """

    global current_pdf_text
    global current_pdf_path

    try:

        reader = PdfReader(file_path)

        pages = []

        for page in reader.pages:

            text = page.extract_text()

            if text:
                pages.append(text)

        full_text = "\n".join(pages).strip()

        if not full_text:

            return "No readable text found in the PDF."

        # ----------------------------------------------------
        # Store currently loaded PDF
        # ----------------------------------------------------

        current_pdf_text = full_text
        current_pdf_path = file_path

        # ----------------------------------------------------
        # Split PDF into chunks
        # ----------------------------------------------------

        chunks = chunk_text(
            full_text
        )

        print(
            f"📄 PDF loaded: {len(chunks)} chunks created."
        )

        # ----------------------------------------------------
        # Store chunks in Qdrant RAG
        # ----------------------------------------------------

        store_pdf_chunks(
            chunks,
            file_path
        )

        return full_text

    except Exception as e:

        print(
            "PDF reading warning:",
            e
        )

        return "Unable to read the PDF."
def store_pdf_chunks(
    chunks,
    file_path
):
    """
    Create embeddings for PDF chunks
    and store them in the document Qdrant collection.
    """

    try:

        points = []

        for index, chunk in enumerate(chunks):

            embedding = get_document_embedding(
                chunk
            )

            point_id = str(
                uuid.uuid4()
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "text": chunk,
                        "source": file_path,
                        "chunk_index": index
                    }
                )
            )

        if points:

            document_qdrant.upsert(
                collection_name=DOCUMENT_COLLECTION,
                points=points
            )

        print(
            f"🧠 Stored {len(points)} document chunks in RAG."
        )

        return True

    except Exception as e:

        print(
            "Document RAG storage warning:",
            e
        )

        return False
def search_document_rag(
    question,
    limit=5
):
    """
    Retrieve the most relevant document chunks
    for a user's question.
    """

    try:

        question_embedding = get_document_embedding(
            question
        )

        results = document_qdrant.query_points(
            collection_name=DOCUMENT_COLLECTION,
            query=question_embedding,
            limit=limit,
            with_payload=True,
            score_threshold=0.45
        ).points

        chunks = []

        for result in results:

            payload = result.payload or {}

            text = payload.get(
                "text",
                ""
            )

            # Make sure only text is added
            if isinstance(text, str) and text.strip():

                chunks.append(
                    text.strip()
                )

        return "\n\n".join(chunks)

    except Exception as e:

        print(
            "Document RAG search warning:",
            e
        )

        return ""
def get_current_pdf():

    global current_pdf_text

    if current_pdf_text:

        return current_pdf_text

    return ""


def get_current_pdf_path():

    global current_pdf_path

    return current_pdf_path
# ============================================================
# WEB RESEARCH
# ============================================================

def web_search(query, max_results=5):
    
    """
    Search the web and return useful results for the AI.
    """

    try:
        results = DDGS().text(
            query,
            max_results=max_results
        )

        if not results:
            return "No web results found."

        formatted_results = []

        for index, result in enumerate(results, start=1):

            title = result.get(
                "title",
                "No title"
            )

            body = result.get(
                "body",
                ""
            )

            url = result.get(
                "href",
                ""
            )

            formatted_results.append(
                f"{index}. {title}\n"
                f"{body}\n"
                f"Source: {url}"
            )

        return "\n\n".join(
            formatted_results
        )

    except Exception as e:

        print(
            "Web search warning:",
            e
        )

        return "Web search failed."


# ============================================================
# MEM0 CONFIGURATION
# ============================================================
#
# IMPORTANT:
# Your current working setup uses:
#
# nomic-embed-text:latest
# Ollama
# 768 dimensions
#
# Do NOT change this to 384.
#
# ============================================================

config = {

    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "gayathri_memory",
            "path": "qdrant_storage",
            "embedding_model_dims": 768
        }
    },

    "llm": {
        "provider": "groq",
        "config": {
            "model": MODEL,
            "temperature": 0.1,
            "api_key": GROQ_API_KEY
        }
    },

    "embedder": {
        "provider": "ollama",
        "config": {
            "model": "nomic-embed-text:latest",
            "ollama_base_url": "http://localhost:11434"
        }
    }
}


# ============================================================
# CREATE MEMORY
# ============================================================

memory = Memory.from_config(config)
# ============================================================
# DOCUMENT RAG QDRANT
# ============================================================

document_qdrant = QdrantClient(
    path="document_qdrant_storage"
)

DOCUMENT_COLLECTION = "gayathri_documents"


def ensure_document_collection():

    try:

        collections = document_qdrant.get_collections()

        collection_names = [
            collection.name
            for collection in collections.collections
        ]

        if DOCUMENT_COLLECTION not in collection_names:

            document_qdrant.create_collection(
                collection_name=DOCUMENT_COLLECTION,
                vectors_config=VectorParams(
                    size=768,
                    distance=Distance.COSINE
                )
            )

            print(
                "🗄️ Document RAG collection created."
            )

    except Exception as e:

        print(
            "Document Qdrant warning:",
            e
        )


ensure_document_collection()


# ============================================================
# CONVERSATION HISTORY
# ============================================================

conversation_history = deque(maxlen=10)


def clean_user_message(message):
    """
    Remove accidental terminal-style prefixes.
    """

    text = (message or "").strip()

    text = re.sub(
        r"^(you|user)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text.strip()


# ============================================================
# STRUCTURED PERSONAL PROFILE
# ============================================================

PROFILE_FILE = "user_profile.json"


def default_profile():
    return {
        "goals": [],
        "learning": [],
        "likes": [],
        "preferences": [],
        "loves": [],
        "travel": [],
        "facts": []
    }


def normalize_profile_value(value):
    """
    Normalize text so small wording differences do not create
    duplicate personal information.
    """

    value = str(value or "").strip()

    value = value.rstrip(".!?")

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return value.lower().strip()


def normalize_goal(goal):
    """
    Normalize different ways of saying the same goal.

    Examples:
        "I want to become an AI engineer"
        "to become an AI engineer"
        "become an AI engineer"
        "I want to be an AI engineer"
        "be an AI engineer"
        "an AI engineer"
        "ai engineer"

    All become:

        "ai engineer"
    """

    goal = normalize_profile_value(goal)

    # Remove common prefixes
    goal = re.sub(
        r"^(i\s+want\s+to\s+become|i\s+want\s+to\s+be|my\s+goal\s+is|my\s+aim\s+is)\s+",
        "",
        goal,
        flags=re.IGNORECASE
    )

    goal = re.sub(
        r"^(want\s+to\s+become|want\s+to\s+be|to\s+become|to\s+be|become|be)\s+",
        "",
        goal,
        flags=re.IGNORECASE
    )

    # Remove article
    goal = re.sub(
        r"^(an|a|the)\s+",
        "",
        goal,
        flags=re.IGNORECASE
    )

    # Clean spaces
    goal = re.sub(
        r"\s+",
        " ",
        goal
    )

    return goal.strip().lower()


def deduplicate_profile(data):
    """
    Clean duplicate profile items.

    Goal deduplication is slightly smarter than exact matching.
    Other categories use normalized exact matching.
    """

    default = default_profile()

    cleaned = {}

    for category in default:

        values = data.get(category, [])

        if not isinstance(values, list):
            values = []

        unique = []
        seen = set()

        for value in values:

            if not isinstance(value, str):
                continue

            value = value.strip().rstrip(".!?")

            if not value:
                continue

            if category == "goals":
                key = normalize_goal(value)
            else:
                key = normalize_profile_value(value)

            if not key:
                continue

            if key not in seen:
                seen.add(key)
                unique.append(value)

        cleaned[category] = unique

    return cleaned


def load_user_profile():

    default = default_profile()

    if not os.path.exists(PROFILE_FILE):
        return default

    try:

        with open(
            PROFILE_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        for key in default:

            if not isinstance(data.get(key), list):
                data[key] = []

        cleaned = deduplicate_profile(data)

        # Save cleaned profile if duplicates were found.
        if cleaned != data:

            with open(
                PROFILE_FILE,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    cleaned,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

        return cleaned

    except Exception as e:

        print(
            "Profile loading warning:",
            e
        )

        return default


user_profile = load_user_profile()


def save_user_profile():

    try:

        with open(
            PROFILE_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                user_profile,
                file,
                indent=2,
                ensure_ascii=False
            )

    except Exception as e:

        print(
            "Profile save warning:",
            e
        )


def add_profile_item(
    category,
    value
):

    value = str(value or "").strip().rstrip(".!?")

    if not value:
        return False

    values = user_profile.setdefault(
        category,
        []
    )

    if category == "goals":
        normalized = normalize_goal(value)
    else:
        normalized = normalize_profile_value(value)

    for existing in values:

        if category == "goals":
            existing_normalized = normalize_goal(existing)
        else:
            existing_normalized = normalize_profile_value(existing)

        if existing_normalized == normalized:
            return False

    values.append(value)

    save_user_profile()

    return True


def remove_profile_item(
    category,
    value
):

    value = str(value or "").strip()

    if category == "goals":
        normalized = normalize_goal(value)
    else:
        normalized = normalize_profile_value(value)

    values = user_profile.get(
        category,
        []
    )

    new_values = []

    for item in values:

        if category == "goals":
            item_normalized = normalize_goal(item)
        else:
            item_normalized = normalize_profile_value(item)

        if item_normalized != normalized:
            new_values.append(item)

    user_profile[category] = new_values

    save_user_profile()


def cleanup_profile():

    global user_profile

    cleaned = deduplicate_profile(
        user_profile
    )

    if cleaned != user_profile:

        user_profile = cleaned

        save_user_profile()

        print(
            "🧹 Duplicate profile memories cleaned."
        )


# ============================================================
# PROFILE TEXT
# ============================================================

def profile_text():

    labels = {

        "goals": "Goals",

        "learning": "Learning",

        "likes": "Likes",

        "preferences": "Preferences",

        "loves": "Loves",

        "travel": "Travel plans",

        "facts": "Facts"
    }

    lines = []

    for key, label in labels.items():

        values = user_profile.get(
            key,
            []
        )

        if values:

            lines.append(
                f"{label}: "
                + "; ".join(values)
            )

    return "\n".join(lines)


# ============================================================
# MIGRATE OLD MEM0 MEMORIES
# ============================================================

def rebuild_profile_from_existing_memories():

    try:

        result = memory.get_all(
            user_id=USER_ID
        )

        results = (
            result.get(
                "results",
                []
            )
            if isinstance(result, dict)
            else []
        )

        for item in results:

            text = (
                item.get("memory") or ""
            ).strip()

            if not text:
                continue

            low = text.lower()

            if low.startswith(
                "user's goal is "
            ):

                add_profile_item(
                    "goals",
                    text[len("User's goal is "):]
                )

            elif low.startswith(
                "user is learning "
            ):

                add_profile_item(
                    "learning",
                    text[len("User is learning "):]
                )

            elif low.startswith(
                "user likes "
            ):

                add_profile_item(
                    "likes",
                    text[len("User likes "):]
                )

            elif low.startswith(
                "user prefers "
            ):

                add_profile_item(
                    "preferences",
                    text[len("User prefers "):]
                )

            elif low.startswith(
                "user loves "
            ):

                add_profile_item(
                    "loves",
                    text[len("User loves "):]
                )

            elif low.startswith(
                "user wants to go to "
            ):

                add_profile_item(
                    "travel",
                    text[len("User wants to go to "):]
                )

    except Exception:
        pass

    cleanup_profile()


# ============================================================
# REMINDER SCHEDULER
# ============================================================

TIMEZONE = ZoneInfo(
    "Asia/Kolkata"
)

scheduler = BackgroundScheduler(
    timezone=TIMEZONE,
    job_defaults={
        "coalesce": True,
        "max_instances": 1,
        "misfire_grace_time": 60
    }
)

scheduler.start()

print("⏰ Reminder scheduler started.")


# ============================================================
# PERSISTENT REMINDERS
# ============================================================

REMINDERS_FILE = "reminders.json"


def reminder_job(task):

    print()
    print("🔔 REMINDER")
    print(f"👉 {task}")

    # Debug file - confirms that APScheduler actually fired
    try:

        with open(
            "reminder_debug.txt",
            "a",
            encoding="utf-8"
        ) as f:

            f.write(
                f"REMINDER FIRED: {task}\n"
            )

    except Exception as e:

        print(
            "Reminder debug error:",
            e
        )

    # Windows notification
    try:

        toast = Notification(
            app_id="Self-Learning AI Agent",
            title="🔔 Reminder",
            msg=task
        )

        toast.show()

    except Exception as e:

        print(
            "Notification error:",
            e
        )

    print(
        "You: ",
        end="",
        flush=True
    )


def save_reminders_to_disk():

    try:

        reminders = []

        for job in scheduler.get_jobs():

            if not job.id.startswith(
                "reminder_"
            ):
                continue

            run_time = None

            try:

                run_time = job.trigger.run_date

            except Exception:
                pass

            if run_time is None:
                continue

            if run_time.tzinfo is None:

                run_time = run_time.replace(
                    tzinfo=TIMEZONE
                )

            else:

                run_time = run_time.astimezone(
                    TIMEZONE
                )

            task = ""

            if job.args:

                task = str(
                    job.args[0]
                )

            reminders.append({

                "id": job.id,

                "task": task,

                "run_time": run_time.isoformat()

            })

        with open(
            REMINDERS_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                reminders,
                file,
                indent=2
            )

    except Exception as e:

        print(
            "Reminder save warning:",
            e
        )


# ============================================================
# REMINDER DETECTION
# ============================================================

def is_reminder_request(
    user_message
):

    text = user_message.lower().strip()

    reminder_words = [

        "remind me",

        "reminder",

        "remind me to",

        "set a reminder",

        "set reminder"

    ]

    return any(
        phrase in text
        for phrase in reminder_words
    )


def is_list_reminders_request(
    user_message
):

    text = user_message.lower().strip()

    return any(
        phrase in text
        for phrase in [

            "what reminders do i have",

            "show my reminders",

            "list my reminders",

            "what are my reminders",

            "show reminders",

            "list reminders"

        ]
    )


def is_cancel_reminder_request(
    user_message
):

    text = user_message.lower().strip()

    return any(
        phrase in text
        for phrase in [

            "cancel reminder",

            "cancel my reminder",

            "cancel all reminders",

            "delete reminder",

            "delete all reminders",

            "remove reminder",

            "remove all reminders",

            "clear reminder",

            "clear all reminders"

        ]
    )


# ============================================================
# CREATE REMINDER
# ============================================================

def create_reminder(
    user_message
):

    now = datetime.now(
        TIMEZONE
    )

    prompt = f"""
Extract a reminder from the user's message.

Current date and time in India:
{now.strftime('%Y-%m-%d %H:%M:%S')}

User message:
{user_message}

Return ONLY valid JSON in this exact format:

{{
  "when": "YYYY-MM-DDTHH:MM:SS",
  "task": "short reminder task"
}}

Resolve:
- today
- tomorrow
- Monday
- next Monday
- 9 AM
- 6:30 PM
- in 2 minutes
- in 1 hour

The task should describe what the user wants to remember.
"""

    try:

        raw = ask_groq(
            prompt
        ).strip()

        match = re.search(
            r"\{.*\}",
            raw,
            re.DOTALL
        )

        if not match:

            return (
                "I couldn't understand "
                "the reminder time."
            )

        data = json.loads(
            match.group(0)
        )

        when_text = data.get(
            "when"
        )

        task = data.get(
            "task"
        )

        if not when_text or not task:

            return (
                "I couldn't understand "
                "the reminder details."
            )

        reminder_time = datetime.fromisoformat(
            when_text
        )

        if reminder_time.tzinfo is None:

            reminder_time = reminder_time.replace(
                tzinfo=TIMEZONE
            )

        else:

            reminder_time = reminder_time.astimezone(
                TIMEZONE
            )

        if reminder_time <= now:

            return (
                "That reminder time has already "
                "passed. Please give me a future time."
            )

        job_id = (
            "reminder_"
            + str(
                int(
                    reminder_time.timestamp()
                )
            )
        )

        # Make sure scheduler is running
        if not scheduler.running:

            scheduler.start()

        scheduler.add_job(
            reminder_job,
            trigger="date",
            run_date=reminder_time,
            args=[task],
            id=job_id,
            replace_existing=True,
            misfire_grace_time=60
        )

        save_reminders_to_disk()

        save_memory(
            "User has a reminder to "
            f"{task} at "
            f"{reminder_time.strftime('%Y-%m-%d %I:%M %p')} "
            "India time."
        )

        print(
            "⏰ Reminder scheduled for "
            f"{reminder_time.strftime('%d %B %Y at %I:%M %p')} IST"
        )

        return (
            f"Done bro! I'll remind you to {task} on "
            f"{reminder_time.strftime('%d %B %Y at %I:%M %p')} IST."
        )

    except Exception as e:

        print(
            "Reminder warning:",
            e
        )

        return (
            "I couldn't create that reminder. "
            "Please try again with a clear date and time."
        )


# ============================================================
# LOAD SAVED REMINDERS
# ============================================================

def load_saved_reminders():

    if not os.path.exists(
        REMINDERS_FILE
    ):
        return

    try:

        with open(
            REMINDERS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            reminders = json.load(file)

        restored = 0

        now = datetime.now(
            TIMEZONE
        )

        for reminder in reminders:

            try:

                run_time = datetime.fromisoformat(
                    reminder["run_time"]
                )

                if run_time.tzinfo is None:

                    run_time = run_time.replace(
                        tzinfo=TIMEZONE
                    )

                else:

                    run_time = run_time.astimezone(
                        TIMEZONE
                    )

                if run_time <= now:

                    continue

                scheduler.add_job(
                    reminder_job,
                    trigger="date",
                    run_date=run_time,
                    args=[
                        reminder["task"]
                    ],
                    id=reminder["id"],
                    replace_existing=True,
                    misfire_grace_time=60
                )

                restored += 1

            except Exception as e:

                print(
                    "Reminder restore warning:",
                    e
                )

        if restored:

            print(
                f"🔄 Restored {restored} saved reminder(s)."
            )

    except Exception as e:

        print(
            "Reminder loading warning:",
            e
        )


# ============================================================
# LIST REMINDERS
# ============================================================

def list_reminders():

    reminders = []

    try:

        for job in scheduler.get_jobs():

            if not job.id.startswith(
                "reminder_"
            ):
                continue

            task = ""

            if job.args:

                task = str(
                    job.args[0]
                )

            run_time = None

            try:

                run_time = job.trigger.run_date

            except Exception:
                pass

            if run_time is None:
                continue

            if run_time.tzinfo is None:

                run_time = run_time.replace(
                    tzinfo=TIMEZONE
                )

            else:

                run_time = run_time.astimezone(
                    TIMEZONE
                )

            reminders.append({

                "id": job.id,

                "task": task,

                "run_time": run_time

            })

        reminders.sort(
            key=lambda item: item["run_time"]
        )

    except Exception as e:

        print(
            "Reminder list warning:",
            e
        )

    return reminders


def show_reminders():

    reminders = list_reminders()

    if not reminders:

        return (
            "You don't have any pending reminders."
        )

    lines = [
        "⏰ Your pending reminders:"
    ]

    for index, reminder in enumerate(
        reminders,
        start=1
    ):

        run_time = reminder[
            "run_time"
        ]

        lines.append(
            f"{index}. "
            f"{reminder['task']} — "
            f"{run_time.strftime('%d %B %Y at %I:%M %p')} IST"
        )

    return "\n".join(
        lines
    )


# ============================================================
# CANCEL REMINDERS
# ============================================================

def cancel_reminders(
    user_message
):

    text = user_message.lower().strip()

    reminders = list_reminders()

    if not reminders:

        return (
            "You don't have any pending reminders."
        )

    if any(
        phrase in text
        for phrase in [

            "cancel all",

            "delete all reminders",

            "remove all reminders",

            "clear all reminders"

        ]
    ):

        count = 0

        for reminder in reminders:

            try:

                scheduler.remove_job(
                    reminder["id"]
                )

                count += 1

            except Exception:
                pass

        save_reminders_to_disk()

        return (
            f"Done bro! Cancelled {count} reminder(s)."
        )


    # ========================================================
    # TRY GROQ TO IDENTIFY THE TASK
    # ========================================================

    prompt = f"""
Identify the reminder task the user wants to cancel.

Pending reminders:
{chr(10).join('- ' + r['task'] for r in reminders)}

User message:
{user_message}

Return ONLY the task text that best matches the user's request.

If no reminder matches, return NONE.
"""

    try:

        target = ask_groq(
            prompt
        ).strip()

    except Exception:

        target = ""

    if (
        target
        and target.upper() != "NONE"
    ):

        target_words = set(
            re.findall(
                r"[a-z0-9]+",
                target.lower()
            )
        )

        best = None
        best_score = 0

        for reminder in reminders:

            task_words = set(
                re.findall(
                    r"[a-z0-9]+",
                    reminder["task"].lower()
                )
            )

            score = len(
                target_words
                &
                task_words
            )

            if score > best_score:

                best = reminder
                best_score = score

        if (
            best is not None
            and best_score > 0
        ):

            try:

                scheduler.remove_job(
                    best["id"]
                )

                save_reminders_to_disk()

                return (
                    "Done bro! Cancelled the reminder: "
                    f"{best['task']}."
                )

            except Exception:
                pass


    # ========================================================
    # DETERMINISTIC FALLBACK
    # ========================================================

    stop_words = {

        "cancel",
        "cancelled",
        "delete",
        "remove",
        "clear",
        "my",
        "the",
        "a",
        "an",
        "reminder",
        "remind",
        "me",
        "please",
        "can",
        "you",
        "could",
        "to",
        "for"

    }

    query_words = (
        set(
            re.findall(
                r"[a-z0-9]+",
                text
            )
        )
        -
        stop_words
    )

    best = None
    best_score = 0

    for reminder in reminders:

        task_words = set(
            re.findall(
                r"[a-z0-9]+",
                reminder["task"].lower()
            )
        )

        score = len(
            query_words
            &
            task_words
        )

        if score > best_score:

            best = reminder
            best_score = score

    if (
        best is not None
        and best_score > 0
    ):

        try:

            scheduler.remove_job(
                best["id"]
            )

            save_reminders_to_disk()

            return (
                "Done bro! Cancelled the reminder: "
                f"{best['task']}."
            )

        except Exception:
            pass

    return (
        "I couldn't find a matching reminder. "
        "Try 'show my reminders' first."
    )

    # --------------------------------------------------------
    # Try Groq to identify the task
    # --------------------------------------------------------

    prompt = f"""
Identify the reminder task the user wants to cancel.

Pending reminders:
{chr(10).join('- ' + r['task'] for r in reminders)}

User message:
{user_message}

Return ONLY the task text that best matches the user's request.

If no reminder matches, return NONE.
"""

    try:

        target = ask_groq(
            prompt
        ).strip()

    except Exception:

        target = ""

    if (
        target
        and target.upper() != "NONE"
    ):

        target_words = set(
            re.findall(
                r"[a-z0-9]+",
                target.lower()
            )
        )

        best = None
        best_score = 0

        for reminder in reminders:

            task_words = set(
                re.findall(
                    r"[a-z0-9]+",
                    reminder["task"].lower()
                )
            )

            score = len(
                target_words
                &
                task_words
            )

            if score > best_score:

                best = reminder
                best_score = score

        if (
            best is not None
            and best_score > 0
        ):

            scheduler.remove_job(
                best["id"]
            )

            save_reminders_to_disk()

            return (
                "Done bro! Cancelled the reminder: "
                f"{best['task']}."
            )

    # --------------------------------------------------------
    # Deterministic fallback
    # --------------------------------------------------------

    stop_words = {

        "cancel",

        "cancelled",

        "delete",

        "remove",

        "clear",

        "my",

        "the",

        "a",

        "an",

        "reminder",

        "remind",

        "me",

        "please",

        "can",

        "you",

        "could",

        "to",

        "for"
    }

    query_words = (
        set(
            re.findall(
                r"[a-z0-9]+",
                text
            )
        )
        -
        stop_words
    )

    best = None
    best_score = 0

    for reminder in reminders:

        task_words = set(
            re.findall(
                r"[a-z0-9]+",
                reminder["task"].lower()
            )
        )

        score = len(
            query_words
            &
            task_words
        )

        if score > best_score:

            best = reminder
            best_score = score

    if (
        best is not None
        and best_score > 0
    ):

        scheduler.remove_job(
            best["id"]
        )

        save_reminders_to_disk()

        return (
            "Done bro! Cancelled the reminder: "
            f"{best['task']}."
        )

    return (
        "I couldn't find a matching reminder. "
        "Try 'show my reminders' first."
    )


# ============================================================
# SEARCH MEMORY
# ============================================================

def search_memory(
    user_message
):

    try:

        result = memory.search(
            user_message,
            filters={
                "user_id": USER_ID
            },
            limit=5
        )

        results = result.get(
            "results",
            []
        )

        memories = []

        seen = set()

        for item in results:

            text = (
                item.get("memory") or ""
            ).strip()

            if not text:
                continue

            key = normalize_profile_value(
                text
            )

            if key in seen:
                continue

            seen.add(key)

            memories.append(
                text
            )

        return "\n".join(
            memories
        )

    except Exception as e:

        print(
            "Memory search warning:",
            e
        )

        return ""


# ============================================================
# SAVE MEMORY
# ============================================================

def save_memory(
    memory_text
):

    try:

        memory_text = (
            memory_text or ""
        ).strip()

        if not memory_text:
            return

        existing = search_memory(
            memory_text
        )

        if existing:

            new_normalized = normalize_profile_value(
                memory_text
            )

            for old_memory in existing.splitlines():

                old_normalized = normalize_profile_value(
                    old_memory
                )

                if (
                    old_normalized
                    == new_normalized
                ):

                    print(
                        "🧠 Memory already exists:",
                        memory_text
                    )

                    return

        memory.add(
            memory_text,
            user_id=USER_ID,
            infer=False
        )

        print(
            "🧠 Memory saved:",
            memory_text
        )

    except Exception as e:

        print(
            "Memory save warning:",
            e
        )


# ============================================================
# REMOVE MEMORY
# ============================================================

def remove_memory(
    memory_text
):

    try:

        results = memory.search(
            memory_text,
            filters={
                "user_id": USER_ID
            },
            limit=10
        )

        memories = results.get(
            "results",
            []
        )

        if not memories:

            print(
                "🔍 No matching memory found."
            )

            return

        normalized_target = normalize_profile_value(
            memory_text
        )

        for item in memories:

            stored = (
                item.get("memory") or ""
            ).strip()

            normalized_stored = normalize_profile_value(
                stored
            )

            if (
                normalized_stored
                == normalized_target
            ):

                memory_id = item.get(
                    "id"
                )

                if memory_id:

                    memory.delete(
                        memory_id
                    )

                    print(
                        "🗑️ Memory removed:",
                        stored
                    )

                return

        print(
            "🔍 No exact matching memory found."
        )

    except Exception as e:

        print(
            "Memory removal warning:",
            e
        )


# ============================================================
# AUTOMATIC MEMORY LEARNING
# ============================================================

def automatic_memory_learning(
    user_message
):

    prompt = f"""
Analyze this user message.

Determine whether the user has shared a personal fact,
preference, goal, plan, relationship, location, interest,
or something else useful to remember later.

User message:
{user_message}

If useful personal information exists, return ONLY one
short memory sentence beginning with "User".

Examples:

Message: My favorite food is biryani.
Output: User's favorite food is biryani.

Message: I live in Hyderabad.
Output: User lives in Hyderabad.

Message: I want to visit Japan.
Output: User wants to go to Japan.

Message: I like cricket.
Output: User likes cricket.

Message: What is artificial intelligence?
Output: NONE

Message: Hello.
Output: NONE

Message: What do I like?
Output: NONE

Message: What are my goals?
Output: NONE

Return ONLY the memory sentence or NONE.
"""

    try:

        result = ask_groq(
            prompt
        ).strip()

        if result.upper() == "NONE":
            return False

        if not result.startswith(
            "User"
        ):
            return False

        save_memory(
            result
        )

        return True

    except Exception as e:

        print(
            "Automatic learning warning:",
            e
        )

        return False


# ============================================================
# EXPLICIT MEMORY CORRECTION
# ============================================================

def automatic_memory_correction(
    user_message
):

    text = user_message.strip()

    target = None
    memory_prefix = None
    category = None

    patterns = [

        (
            r"^i\s+(?:don't|do not)\s+like\s+(.+?)"
            r"\s*(?:anymore|any more)\.?$",
            "likes",
            "likes"
        ),

        (
            r"^i\s+no\s+longer\s+like\s+(.+?)\s*\.?$",
            "likes",
            "likes"
        ),

        (
            r"^i\s+(?:don't|do not)\s+want\s+to\s+go\s+to\s+(.+?)"
            r"\s*(?:anymore|any more)\.?$",
            "wants to go to",
            "travel"
        ),

        (
            r"^i\s+no\s+longer\s+want\s+to\s+go\s+to\s+(.+?)"
            r"\s*\.?$",
            "wants to go to",
            "travel"
        )
    ]

    for pattern, prefix, profile_category in patterns:

        match = re.match(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            target = (
                match.group(1)
                .strip()
                .rstrip(".!?")
            )

            memory_prefix = prefix
            category = profile_category

            break

    if not target:
        return False

    old_memory = (
        f"User {memory_prefix} {target}."
    )

    try:

        results = memory.search(
            old_memory,
            filters={
                "user_id": USER_ID
            },
            limit=10
        )

        memories = results.get(
            "results",
            []
        )

        normalized_target = normalize_profile_value(
            old_memory
        )

        for item in memories:

            stored = (
                item.get("memory") or ""
            ).strip()

            normalized_stored = normalize_profile_value(
                stored
            )

            if (
                normalized_stored
                == normalized_target
            ):

                memory_id = item.get(
                    "id"
                )

                if memory_id:

                    memory.delete(
                        memory_id
                    )

                    print(
                        "🔄 Updating related memory..."
                    )

                    print(
                        "🗑️ Old memory removed:",
                        stored
                    )

            break

        if category == "likes":

            remove_profile_item(
                "likes",
                target
            )

        elif category == "travel":

            remove_profile_item(
                "travel",
                target
            )

        return True

    except Exception as e:

        print(
            "Memory correction warning:",
            e
        )

        return True


# ============================================================
# LEARN FROM KNOWN USER PATTERNS
# ============================================================

def learn_from_message(
    user_message
):

    text = user_message.strip()

    lower = text.lower()

    # --------------------------------------------------------
    # DO NOT SAVE QUESTIONS
    # --------------------------------------------------------

    question_words = [

        "what",

        "where",

        "when",

        "why",

        "how",

        "who",

        "which",

        "do i",

        "did i",

        "am i",

        "can i",

        "will i",

        "is my",

        "are my"
    ]

    if any(
        lower.startswith(word)
        for word in question_words
    ):

        return False

    # --------------------------------------------------------
    # FAVORITE PROGRAMMING LANGUAGE
    # --------------------------------------------------------

    match = re.search(
        r"my favorite programming language is\s+(.+)",
        text,
        re.IGNORECASE
    )

    if match:

        language = (
            match.group(1)
            .strip()
            .rstrip(".!?")
        )

        save_memory(
            "User's favorite programming language is "
            f"{language}."
        )

        add_profile_item(
            "facts",
            "User's favorite programming language is "
            f"{language}"
        )

        return True

    # --------------------------------------------------------
    # NAME
    # --------------------------------------------------------

    match = re.search(
        r"my name is\s+(.+)",
        text,
        re.IGNORECASE
    )

    if match:

        name = (
            match.group(1)
            .strip()
            .rstrip(".!?")
        )

        save_memory(
            f"User's name is {name}."
        )

        add_profile_item(
            "facts",
            f"User's name is {name}"
        )

        return True

    # --------------------------------------------------------
    # SISTER NAME
    # --------------------------------------------------------

    match = re.search(
        r"my sister(?:'s)? name is\s+(.+)",
        text,
        re.IGNORECASE
    )

    if match:

        name = (
            match.group(1)
            .strip()
            .rstrip(".!?")
        )

        save_memory(
            f"User's sister's name is {name}."
        )

        add_profile_item(
            "facts",
            f"User's sister's name is {name}"
        )

        return True

    # --------------------------------------------------------
    # BROTHER NAME
    # --------------------------------------------------------

    match = re.search(
        r"my brother(?:'s)? name is\s+(.+)",
        text,
        re.IGNORECASE
    )

    if match:

        name = (
            match.group(1)
            .strip()
            .rstrip(".!?")
        )

        save_memory(
            f"User's brother's name is {name}."
        )

        add_profile_item(
            "facts",
            f"User's brother's name is {name}"
        )

        return True

    # --------------------------------------------------------
    # GOAL
    # --------------------------------------------------------

    goal_patterns = [

        r"i want to become\s+(.+)",

        r"i want to be\s+(.+)",

        r"my goal is\s+(.+)",

        r"my aim is\s+(.+)"
    ]

    for pattern in goal_patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            goal = (
                match.group(1)
                .strip()
                .rstrip(".!?")
            )

            # IMPORTANT:
            # Save exactly once.
            save_memory(
                f"User's goal is {goal}."
            )

            add_profile_item(
                "goals",
                goal
            )

            return True

    # --------------------------------------------------------
    # TRAVEL / DESTINATION
    # --------------------------------------------------------

    match = re.search(
        r"(?:i want to go to|i want to visit|"
        r"i plan to travel to)\s+(.+)",
        text,
        re.IGNORECASE
    )

    if match:

        destination = (
            match.group(1)
            .strip()
            .rstrip(".!?")
        )

        save_memory(
            f"User wants to go to {destination}."
        )

        add_profile_item(
            "travel",
            destination
        )

        return True

    # --------------------------------------------------------
    # LEARNING
    # --------------------------------------------------------

    match = re.search(
        r"(?:i am|i'm)\s+learning\s+(.+)",
        text,
        re.IGNORECASE
    )

    if not match:

        match = re.search(
            r"i want to learn\s+(.+)",
            text,
            re.IGNORECASE
        )

    if match:

        subject = (
            match.group(1)
            .strip()
            .rstrip(".!?")
        )

        save_memory(
            f"User is learning {subject}."
        )

        add_profile_item(
            "learning",
            subject
        )

        return True

    # --------------------------------------------------------
    # PREFERENCES / LIKES / LOVES
    # --------------------------------------------------------

    patterns = [

        (
            r"i prefer\s+(.+)",
            "User prefers {}.",
            "preferences"
        ),

        (
            r"i like\s+(.+)",
            "User likes {}.",
            "likes"
        ),

        (
            r"i love\s+(.+)",
            "User loves {}.",
            "loves"
        )
    ]

    for pattern, template, category in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            value = (
                match.group(1)
                .strip()
                .rstrip(".!?")
            )

            save_memory(
                template.format(value)
            )

            add_profile_item(
                category,
                value
            )

            return True

    return False


# ============================================================
# CALCULATOR DETECTION
# ============================================================

def is_math_question(
    message
):

    text = message.lower()

    math_words = [

        "calculate",

        "solve",

        "multiply",

        "divided",

        "plus",

        "minus",

        "times",

        "percentage",

        "percent"
    ]

    has_number = any(
        char.isdigit()
        for char in text
    )

    has_math_symbol = any(
        symbol in text
        for symbol in [
            "+",
            "-",
            "*",
            "/",
            "%"
        ]
    )

    has_math_word = any(
        word in text
        for word in math_words
    )

    return (
        has_number
        and
        (
            has_math_symbol
            or
            has_math_word
        )
    )


# ============================================================
# EXTRACT MATH EXPRESSION
# ============================================================

def extract_expression(
    user_message
):

    prompt = f"""
Extract ONLY the mathematical expression.

Return ONLY the expression.

Message:
{user_message}

Examples:

What is 25 multiplied by 4?
25 * 4

Calculate 100 + 50.
100 + 50

What is 200 divided by 10?
200 / 10
"""

    return ask_groq(
        prompt
    )


# ============================================================
# MEMORY QUESTION DETECTION
# ============================================================

def is_memory_question(
    user_message
):

    lower = user_message.lower().strip()

    memory_keywords = [

        "what is my",

        "what's my",

        "what do i",

        "what am i",

        "where do i",

        "do you remember",

        "remember my",

        "who is my",

        "tell me my",

        "what are my goals",

        "what are my goal",

        "what is my goal",

        "what am i learning",

        "what do you know about me",

        "what do you remember about me",

        "what do i like",

        "what are my likes",

        "what do i love",

        "what are my preferences"
    ]

    return any(
        keyword in lower
        for keyword in memory_keywords
    )


# ============================================================
# DECISION MAKER
# ============================================================

def decide_action(
    user_message
):

    lower = user_message.lower().strip()
        # --------------------------------------------------------
    # PDF / DOCUMENT
    # --------------------------------------------------------

    pdf_path_pattern = r'(?i)([A-Za-z]:\\[^"\n]*?\.pdf|[^"\n]*?\.pdf)'

    pdf_match = re.search(
        pdf_path_pattern,
        user_message
    )

    if pdf_match:
        return "PDF"

    # --------------------------------------------------------
    # REMINDER
    # --------------------------------------------------------

    if (
        is_reminder_request(
            user_message
        )
        or
        is_list_reminders_request(
            user_message
        )
        or
        is_cancel_reminder_request(
            user_message
        )
    ):

        return "REMINDER"

    # --------------------------------------------------------
    # CALCULATOR
    # --------------------------------------------------------

    if is_math_question(
        user_message
    ):

        return "CALCULATOR"

    # --------------------------------------------------------
    # TIME
    # --------------------------------------------------------

    time_keywords = [

        "current time",

        "what time is it",

        "time now",

        "what's the time",

        "what is the time"
    ]

    if any(
        keyword in lower
        for keyword in time_keywords
    ):

        return "TIME"

    # --------------------------------------------------------
    # MEMORY
    # --------------------------------------------------------

    if is_memory_question(
        user_message
    ):

        return "MEMORY"

    # --------------------------------------------------------
    # PLANNING
    # --------------------------------------------------------

    plan_keywords = [

        "roadmap",

        "road map",

        "what should i do next",

        "what do i do next",

        "give me a plan",

        "make me a plan",

        "create a plan",

        "plan for me",

        "next steps",

        "how should i start",

        "how can i learn"
    ]

    if any(
        keyword in lower
        for keyword in plan_keywords
    ):

        return "PLAN"


    # --------------------------------------------------------
    # WEB SEARCH
    # --------------------------------------------------------

    web_keywords = [
        # Explicit web search
        "search the web",
        "search online",
        "search internet",
        "web search",
        "look it up",
        "look this up",
        "find online",
        "find on the internet",
        "search for",

        # Current / latest information
        "latest",
        "current",
        "currently",
        "recent",
        "recently",
        "today",
        "tonight",
        "this week",
        "this month",
        "right now",

        # News / updates
        "latest news",
        "current news",
        "recent news",
        "today's news",
        "today news",
        "breaking news",
        "news about",
        "latest update",
        "latest updates",
        "recent update",
        "recent updates",
        "current update",
        "current updates",
        "what happened today",
        "what is happening",

        # Results / winners / scores
        "who won",
        "who wins",
        "who lost",
        "winner of",
        "winners of",
        "result of",
        "results of",
        "latest score",
        "latest scores",
        "current score",
        "current scores",
        "live score",
        "live scores",

        # Sports / cricket
        "ipl",
        "cricket news",
        "cricket score",
        "cricket scores",
        "cricket result",
        "cricket results",
        "match result",
        "match results",

        # General research
        "research",
        "research about",
        "find information about",
        "information about"
    ]

    if any(
        keyword in lower
        for keyword in web_keywords
    ):

        return "WEB"

    

    # --------------------------------------------------------
    # CURRENTLY LOADED PDF
    # --------------------------------------------------------

    if get_current_pdf():

        recent_context = get_conversation_context()

        document_prompt = f"""
Decide whether the user's latest question is about
the currently loaded PDF/document.

Recent conversation:
{recent_context}

Latest user question:
{user_message}

Return ONLY one word:

PDF
or
CHAT

Choose PDF when the question is asking for information
that would normally be found inside the loaded document,
or when the question clearly continues a discussion
about the loaded document.

Choose CHAT for general knowledge questions that do
not depend on the loaded document.

Examples:

"What is the course name?" -> PDF

"Who is the person mentioned?" -> PDF

"What technologies are used in that project?" -> PDF

"Which project uses QR?" -> PDF

"What is the date on the certificate?" -> PDF

"Who is the CEO of Microsoft?" -> CHAT

"What is Python?" -> CHAT

"Tell me a joke." -> CHAT

Latest question:
{user_message}
"""

        route = ask_groq(
            document_prompt
        ).strip().upper()

        if route == "PDF":
            return "PDF"

    return "CHAT"
# ============================================================
# DIRECT PROFILE ANSWERS
# ============================================================
#
# THIS IS THE IMPORTANT FIX.
#
# Personal memory questions are NOT sent to Groq for the
# actual answer.
#
# This prevents:
#
# Goal 1: AI engineer
# Goal 2: AI engineer
#
# from being generated by the LLM.
#
# ============================================================

def answer_from_memory(
    user_message
):

    lower = user_message.lower().strip()

    cleanup_profile()

    # --------------------------------------------------------
    # GOALS
    # --------------------------------------------------------

    if (
        "what are my goals" in lower
        or "what are my goal" in lower
        or "what is my goal" in lower
    ):

        goals = user_profile.get(
            "goals",
            []
        )

        if not goals:

            return (
                "I don't have any goals stored yet."
            )

        goals = deduplicate_profile(
            {
                **default_profile(),
                "goals": goals
            }
        )["goals"]

        if len(goals) == 1:

            return (
                f"Your goal is to {goals[0]}."
            )

        lines = [
            "Your goals are:"
        ]

        for index, goal in enumerate(
            goals,
            start=1
        ):

            lines.append(
                f"{index}. {goal}"
            )

        return "\n".join(
            lines
        )

    # --------------------------------------------------------
    # LEARNING
    # --------------------------------------------------------

    if (
        "what am i learning" in lower
        or "what do i learn" in lower
    ):

        learning = user_profile.get(
            "learning",
            []
        )

        if not learning:

            return (
                "I don't have any learning topics stored yet."
            )

        if len(learning) == 1:

            return (
                f"You're learning {learning[0]}."
            )

        return (
            "You're learning:\n"
            +
            "\n".join(
                f"{i}. {item}"
                for i, item in enumerate(
                    learning,
                    start=1
                )
            )
        )

    # --------------------------------------------------------
    # LIKES
    # --------------------------------------------------------

    if (
        "what do i like" in lower
        or "what are my likes" in lower
    ):

        likes = user_profile.get(
            "likes",
            []
        )

        if not likes:

            return (
                "I don't have any likes stored yet."
            )

        if len(likes) == 1:

            return (
                f"You like {likes[0]}."
            )

        return (
            "You like:\n"
            +
            "\n".join(
                f"{i}. {item}"
                for i, item in enumerate(
                    likes,
                    start=1
                )
            )
        )

    # --------------------------------------------------------
    # LOVES
    # --------------------------------------------------------

    if "what do i love" in lower:

        loves = user_profile.get(
            "loves",
            []
        )

        if not loves:

            return (
                "I don't have any information about that yet."
            )

        if len(loves) == 1:

            return (
                f"You love {loves[0]}."
            )

        return (
            "You love:\n"
            +
            "\n".join(
                f"{i}. {item}"
                for i, item in enumerate(
                    loves,
                    start=1
                )
            )
        )

    # --------------------------------------------------------
    # PREFERENCES
    # --------------------------------------------------------

    if "what are my preferences" in lower:

        preferences = user_profile.get(
            "preferences",
            []
        )

        if not preferences:

            return (
                "I don't have any preferences stored yet."
            )

        return (
            "Your preferences:\n"
            +
            "\n".join(
                f"{i}. {item}"
                for i, item in enumerate(
                    preferences,
                    start=1
                )
            )
        )

    # --------------------------------------------------------
    # BROAD PERSONAL INFORMATION
    # --------------------------------------------------------

    if (
        "what do you know about me" in lower
        or "what do you remember about me" in lower
    ):

        sections = []

        goals = user_profile.get(
            "goals",
            []
        )

        learning = user_profile.get(
            "learning",
            []
        )

        likes = user_profile.get(
            "likes",
            []
        )

        preferences = user_profile.get(
            "preferences",
            []
        )

        loves = user_profile.get(
            "loves",
            []
        )

        travel = user_profile.get(
            "travel",
            []
        )

        facts = user_profile.get(
            "facts",
            []
        )

        if goals:

            sections.append(
                "Goals: "
                + ", ".join(goals)
            )

        if learning:

            sections.append(
                "Learning: "
                + ", ".join(learning)
            )

        if likes:

            sections.append(
                "Likes: "
                + ", ".join(likes)
            )

        if preferences:

            sections.append(
                "Preferences: "
                + ", ".join(preferences)
            )

        if loves:

            sections.append(
                "Loves: "
                + ", ".join(loves)
            )

        if travel:

            sections.append(
                "Travel plans: "
                + ", ".join(travel)
            )

        if facts:

            sections.append(
                "Facts: "
                + ", ".join(facts)
            )

        if not sections:

            return (
                "I don't have much personal "
                "information about you yet."
            )

        return (
            "Here's what I remember about you:\n\n"
            +
            "\n".join(
                sections
            )
        )

    # --------------------------------------------------------
    # SPECIFIC FACTS
    # --------------------------------------------------------

    memory_text = search_memory(
        user_message
    )

    if not memory_text:

        structured = profile_text()

        if not structured:

            return (
                "I don't have that information about you yet."
            )

        return (
            "Here's what I have stored:\n"
            + structured
        )

    # For a specific personal question, return the relevant
    # stored memory directly rather than asking Groq to
    # rephrase it and possibly invent duplicates.

    lines = []

    seen = set()

    for line in memory_text.splitlines():

        normalized = normalize_profile_value(
            line
        )

        if normalized in seen:
            continue

        seen.add(
            normalized
        )

        lines.append(
            line
        )

    if not lines:

        return (
            "I don't have that information about you yet."
        )

    if len(lines) == 1:

        return lines[0]

    return "\n".join(
        f"{i}. {item}"
        for i, item in enumerate(
            lines,
            start=1
        )
    )


# ============================================================
# CONVERSATION CONTEXT
# ============================================================

def add_to_conversation(
    role,
    message
):

    conversation_history.append({

        "role": role,

        "message": message
    })


def get_conversation_context():

    if not conversation_history:
        return ""

    lines = []

    for item in conversation_history:

        lines.append(
            f"{item['role'].upper()}: "
            f"{item['message']}"
        )

    return "\n".join(
        lines
    )

# ============================================================
# MULTI-STEP AGENT EXECUTION
# ============================================================

def create_agent_plan(user_message):
    """
    Create a small execution plan for complex user requests.
    Returns only the actual actions that need to be executed.
    The final answer is handled automatically by the executor.
    """

    prompt = f"""
You are the planning component of an AI agent.

Analyze the user's request and create the smallest possible
execution plan.

User request:
{user_message}

Return ONLY a numbered list of executable actions.

IMPORTANT RULES:

1. Use one step for a simple request.

2. Use multiple steps only when the user genuinely asks
   for multiple actions.

3. Each step must describe exactly ONE action.

4. NEVER create a step such as:
   - "Answer the user"
   - "Give the final answer"
   - "Combine the results"
   - "Respond to the user"

   The agent automatically creates the final answer after
   all executable steps finish.

5. Available capabilities are:

   - CALCULATOR: mathematical calculations
   - TIME: current time
   - WEB: current/latest information or internet research
   - PDF: reading or asking questions about a PDF
   - MEMORY: information stored about the user
   - REMINDER: creating, listing, or cancelling reminders
   - PLAN: creating a practical plan
   - CHAT: normal conversation

6. Choose the correct capability for each action.

7. Mathematical operations MUST be treated as CALCULATOR
   actions.

8. Current time requests MUST be treated as TIME actions.

9. Latest/current/recent internet information MUST be
   treated as WEB actions.

10. Questions about a loaded PDF MUST be treated as PDF
    actions.

11. Do not invent tools or capabilities.

12. Do not explain your reasoning.

Examples:

User:
"What is 25 multiplied by 4 and then tell me what time it is?"

Output:
1. Calculate 25 multiplied by 4.
2. Get the current time.

User:
"Read my resume and tell me which project uses QR."

Output:
1. Read the resume PDF.
2. Find the project that uses QR.

User:
"Search the web for the latest IPL result and calculate
how many days ago the match happened."

Output:
1. Search the web for the latest IPL result.
2. Extract the relevant match date.
3. Calculate how many days ago the match happened.

User:
"What is 20 + 30?"

Output:
1. Calculate 20 + 30.

User:
"Who is the CEO of Microsoft?"

Output:
1. Answer the question using normal conversation.

Now create the executable plan.
"""

    try:

        response = ask_groq(
            prompt
        )

        lines = []

        for line in response.splitlines():

            line = line.strip()

            if not line:
                continue

            cleaned = re.sub(
                r"^\s*(?:\d+[\.\)]|-)\s*",
                "",
                line
            ).strip()

            if not cleaned:
                continue

            # Remove accidental final-answer steps
            lower_step = cleaned.lower()

            forbidden_phrases = [
                "answer the user",
                "answer user's",
                "give the final answer",
                "provide the final answer",
                "combine the results",
                "respond to the user",
                "tell the user the result",
                "present the final answer"
            ]

            if any(
                phrase in lower_step
                for phrase in forbidden_phrases
            ):
                continue

            lines.append(
                cleaned
            )

        if not lines:

            return [
                user_message
            ]

        return lines[:8]

    except Exception as e:

        print(
            "Multi-step planning warning:",
            e
        )

        return [
            user_message
        ]


def is_complex_request(user_message):

    lower = user_message.lower()

    multi_step_indicators = [

        "and then",
        "then tell me",
        "then search",
        "then calculate",
        "after that",
        "also find",
        "and calculate",
        "and search",
        "and tell me",
        "first",
        "next",
        "finally",
        "compare",
        "analyze and",
        "read and",
        "search and",
        "find and"
    ]

    return any(
        indicator in lower
        for indicator in multi_step_indicators
    )


def execute_multi_step_agent(
    user_message
):

    print(
        "🤖 Multi-step request detected."
    )

    # --------------------------------------------------------
    # CREATE PLAN
    # --------------------------------------------------------

    plan = create_agent_plan(
        user_message
    )

    if not plan:

        return ask_agent(
            user_message,
            allow_multi_step=False
        )

    print(
        "📝 Agent plan:"
    )

    for index, step in enumerate(
        plan,
        start=1
    ):

        print(
            f"   {index}. {step}"
        )

    results = []

    previous_results = ""

    # --------------------------------------------------------
    # EXECUTE EACH STEP
    # --------------------------------------------------------

    for index, step in enumerate(
        plan,
        start=1
    ):

        print(
            f"⚙️ Executing step {index}/{len(plan)}..."
        )

        # ----------------------------------------------------
        # Build context for this step
        # ----------------------------------------------------

        if previous_results:

            step_prompt = f"""
You are executing step {index} of a multi-step task.

Original user request:
{user_message}

Current step:
{step}

Results from previous steps:
{previous_results}

IMPORTANT:

Complete ONLY the current step.

Use previous step results when the current step
depends on them.

If a previous step produced a number, amount,
product, name, date, or other value needed by
the current step, use that exact value.

Do not redo previous steps.

Do not answer the entire original request.

Return only the result needed for the current step.
"""

        else:

            step_prompt = f"""
You are executing step {index} of a multi-step task.

Original user request:
{user_message}

Current step:
{step}

IMPORTANT:

Complete ONLY the current step.

Do not answer the entire original request.

Return only the result needed for the current step.
"""

        # ----------------------------------------------------
        # EXECUTE STEP
        # ----------------------------------------------------

        try:

            result = ask_agent(
                step_prompt,
                allow_multi_step=False
            )

        except Exception as e:

            result = (
                f"Step failed: {e}"
            )

        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        results.append(
            f"Step {index} result:\n{result}"
        )

        previous_results = "\n\n".join(
            results
        )

    # --------------------------------------------------------
    # COMBINE RESULTS
    # --------------------------------------------------------

    combined_results = "\n\n".join(
        results
    )

    # --------------------------------------------------------
    # FINAL ANSWER
    # --------------------------------------------------------

    final_prompt = f"""
Answer the user's original request.

Original request:
{user_message}

Results produced by each step:
{combined_results}

Rules:

1. Use the actual results produced by the steps.
2. Preserve exact numbers and values.
3. Connect results from different steps correctly.
4. Do not invent information.
5. Do not perform a calculation that was not completed
   by a calculation step.
6. If a step failed, clearly say what could not be completed.
7. Do not mention internal agent implementation.
8. Give one clear and concise final answer.

Now answer the original request.
"""

    return ask_groq(
        final_prompt
    )
# ============================================================
# AI AGENT
# ============================================================

def ask_agent(
    user_message,
    allow_multi_step=True
):

    user_message = clean_user_message(
        user_message
    )
    # --------------------------------------------------------
    # MULTI-STEP AGENT
    # --------------------------------------------------------

    if (
        allow_multi_step
        and
        is_complex_request(
            user_message
        )
    ):

        return execute_multi_step_agent(
            user_message
        )
    # --------------------------------------------------------
    # 1. EXPLICIT MEMORY CORRECTION
    # --------------------------------------------------------

    corrected = automatic_memory_correction(
        user_message
    )

    reminder_command = (
        is_list_reminders_request(
            user_message
        )
        or
        is_cancel_reminder_request(
            user_message
        )
        or
        is_reminder_request(
            user_message
        )
    )

    # --------------------------------------------------------
    # 2. LEARN FROM KNOWN PATTERNS
    # --------------------------------------------------------

    learned = False

    if (
        not corrected
        and
        not reminder_command
    ):

        learned = learn_from_message(
            user_message
        )

    # --------------------------------------------------------
    # 3. AUTOMATIC LEARNING
    # --------------------------------------------------------

    if (
        not learned
        and
        not corrected
        and
        not reminder_command
        and
        not is_memory_question(
            user_message
        )
    ):

        automatic_memory_learning(
            user_message
        )

    # --------------------------------------------------------
    # 4. DECIDE ACTION
    # --------------------------------------------------------

    decision = decide_action(
        user_message
    )

    print(
        "🔎 Decision:",
        decision
    )

    # --------------------------------------------------------
    # 5. REMINDER
    # --------------------------------------------------------

    if decision == "REMINDER":

        if is_list_reminders_request(
            user_message
        ):

            return show_reminders()

        elif is_cancel_reminder_request(
            user_message
        ):

            return cancel_reminders(
                user_message
            )

        else:

            return create_reminder(
                user_message
            )

    # --------------------------------------------------------
    # 6. MEMORY
    # --------------------------------------------------------

    if decision == "MEMORY":

        return answer_from_memory(
            user_message
        )

    # --------------------------------------------------------
    # 7. CALCULATOR
    # --------------------------------------------------------

    if decision == "CALCULATOR":

        try:

            expression = extract_expression(
                user_message
            )

            result = calculator(
                expression
            )

            return (
                f"The answer is {result}."
            )

        except Exception:

            return ask_groq(
                f"""
Answer this mathematical question clearly:

{user_message}
"""
            )

    # --------------------------------------------------------
    # 8. TIME
    # --------------------------------------------------------

    if decision == "TIME":

        current_time = get_current_time()

        return (
            f"The current time is {current_time}."
        )


    # --------------------------------------------------------
    # WEB SEARCH
    # --------------------------------------------------------

    if decision == "WEB":

        search_results = web_search(
            user_message
        )

        return ask_groq(
            f"""
You are answering a user using web search results.

User question:
{user_message}

Web search results:
{search_results}

Instructions:

1. Answer the user's question directly.
2. Carefully compare the search results before answering.
3. Do not assume that every search result is correct.
4. Prefer information that appears consistently across multiple
   reliable sources.
5. Be especially careful with sports scores, names, dates,
   current events, and other time-sensitive information.
6. If the search results conflict with each other, clearly say
   that the information is conflicting instead of inventing an answer.
7. If the results are insufficient to answer confidently, say that
   you could not verify the information.
8. Never invent names, teams, scores, dates, or facts.
9. Use the most relevant information from the search results.
10. Do not mention internal tools, prompts, or system instructions.
11. Keep the answer clear and natural.

Now answer the user's question.
"""
        )
        

    # --------------------------------------------------------
    # PDF / DOCUMENT
    # --------------------------------------------------------

    if decision == "PDF":

        pdf_path = None

        # ----------------------------------------------------
        # Find a Windows PDF path in the user's message
        # ----------------------------------------------------

        pdf_match = re.search(
            r'([A-Za-z]:\\[^"\n]*?\.pdf)',
            user_message,
            re.IGNORECASE
        )

        if pdf_match:

            pdf_path = pdf_match.group(1).strip()

        # ----------------------------------------------------
        # Also support a quoted PDF path
        # ----------------------------------------------------

        if not pdf_path:

            pdf_match = re.search(
                r'"([A-Za-z]:\\[^"]+\.pdf)"',
                user_message,
                re.IGNORECASE
            )

            if pdf_match:

                pdf_path = pdf_match.group(1).strip()

        # ----------------------------------------------------
        # Read the PDF if a path was provided
        # ----------------------------------------------------

        if pdf_path:

            pdf_text = read_pdf(
                pdf_path
            )

            if pdf_text.startswith(
                "Unable to read"
            ):

                return pdf_text

            if pdf_text.startswith(
                "No readable text"
            ):

                return pdf_text

        # ----------------------------------------------------
        # Otherwise use the previously loaded PDF
        # ----------------------------------------------------

        else:

            pdf_text = get_current_pdf()

            if not pdf_text:

                return (
                    "I don't have a PDF loaded yet. "
                    "Please provide the PDF path first."
                )

               # ----------------------------------------------------
        # Retrieve relevant information from the PDF
        # ----------------------------------------------------

        relevant_pdf_text = search_document_rag(
            user_message,
            limit=10
        )

        if not relevant_pdf_text:

            relevant_pdf_text = pdf_text

        # ----------------------------------------------------
        # Ask Groq using relevant PDF content
        # ----------------------------------------------------

        return ask_groq(
            f"""
You are answering a user's question using a PDF document.

Relevant PDF content:
{relevant_pdf_text}

User question:
{user_message}

Instructions:

1. Answer using only the information provided
   in the relevant PDF content.

2. Do not use outside knowledge.

3. Do not invent technologies, tools, features,
   numbers, names, dates, or other facts.

4. If the requested information is not present,
   say exactly:
   "I could not find that information in the PDF."

5. If the user asked to read or load the PDF,
   confirm that it has been loaded and is ready
   for questions.

6. For follow-up questions, understand the
   reference from the conversation, but get the
   actual answer only from the PDF content.

7. Keep the answer clear and concise.

Now answer the user's question.
"""
        )

    
    # --------------------------------------------------------
    # 9. PLAN
    # --------------------------------------------------------

    if decision == "PLAN":

        context = get_conversation_context()

        profile = profile_text()

        prompt = f"""
Create a practical step-by-step plan for the user's request.

User profile:
{profile if profile else "No stored profile."}

Recent conversation:
{context if context else "No previous conversation."}

Current request:
{user_message}

Rules:

1. Make the plan actionable.
2. Make it beginner-friendly when appropriate.
3. Use the user's goals and learning topics when relevant.
4. Do not invent personal facts.
5. Do not mention internal memory systems.
6. Do not mention Qdrant.
7. Do not mention embeddings.
"""

        return ask_groq(
            prompt
        )

    # --------------------------------------------------------
    # 10. NORMAL CHAT
    # --------------------------------------------------------

    memory_text = search_memory(
        user_message
    )

    history_text = get_conversation_context()

    profile = profile_text()

    prompt = f"""
You are a helpful personal AI assistant.

Relevant stored information about the user:

{memory_text if memory_text else "No directly relevant semantic memory."}

Complete structured profile:

{profile if profile else "No structured profile."}

Recent conversation:

{history_text if history_text else "No previous conversation."}

Current user message:

{user_message}

Instructions:

1. Answer the current message directly.
2. Use relevant personal information when appropriate.
3. Use recent conversation when useful.
4. Do not invent personal facts.
5. Do not mention Mem0.
6. Do not mention Qdrant.
7. Do not mention embeddings.
8. Do not mention internal tools.
9. Keep the answer natural and useful.
10. If the user asks a normal knowledge question, answer it normally.
"""

    return ask_groq(
        prompt
    )


# ============================================================
# START AGENT
# ============================================================

print()

print(
    "======================================"
)

print(
    "🤖 SELF-LEARNING AI AGENT"
)

print(
    "======================================"
)

print(
    "⚡ Groq AI"
)

print(
    "🧠 Mem0 Memory"
)

print(
    "🗄️ Qdrant Vector Database"
)

print(
    "🔢 Ollama Nomic Embeddings"
)

print(
    "🧮 Calculator"
)

print(
    "🕐 Time"
)

print(
    "🎯 Automatic Decision Making"
)

print(
    "📚 Learning from User Information"
)

print(
    "💾 Persistent Memory"
)

print(
    "🧹 Memory Deduplication"
)

print(
    "🤖 Automatic Memory Learning"
)

print(
    "🤝 Explicit Memory Correction"
)

print(
    "⏰ Real Reminders"
)

print(
    "🗺️ Smart Planning"
)

print(
    "💬 Conversation Context"
)

print(
    "Type 'exit' to stop."
)

print()


# ============================================================
# INITIALIZE STORED DATA
# ============================================================

cleanup_profile()

rebuild_profile_from_existing_memories()

cleanup_profile()

load_saved_reminders()
# ============================================================
# CHAT LOOP
# ============================================================

def run_agent():

    while True:

        try:

            user_message = input(
                "You: "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt
        ):

            print()
            print(
                "Goodbye bro! 👋"
            )

            break

        if not user_message:
            continue

        if user_message.lower() == "exit":

            print(
                "Goodbye bro! 👋"
            )

            break

        try:

            answer = ask_agent(
                user_message
            )

            print(
                "AI:",
                answer
            )

            add_to_conversation(
                "user",
                user_message
            )

            add_to_conversation(
                "assistant",
                answer
            )

            print()

        except Exception as e:

            print(
                "Error:",
                e
            )

            print()


# ============================================================
# CLEAN SHUTDOWN
# ============================================================

try:

    save_reminders_to_disk()

except Exception:

    pass

# Do not shut down the reminder scheduler
# while the agent is running.
#
# try:
#     scheduler.shutdown(
#         wait=False
#     )
# except Exception:
#     pass



if __name__ == "__main__":
    run_agent()