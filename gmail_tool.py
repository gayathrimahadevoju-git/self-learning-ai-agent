import os
import pickle

from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build


SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly"
]

CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE = "gmail_token.pickle"


def get_gmail_service():

    creds = None

    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "rb") as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())

        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_FILE,
                SCOPES
            )

            creds = flow.run_local_server(
                port=0
            )

        with open(TOKEN_FILE, "wb") as token:
            pickle.dump(creds, token)

    return build(
        "gmail",
        "v1",
        credentials=creds
    )


def get_recent_emails(max_results=10):

    service = get_gmail_service()

    results = service.users().messages().list(
        userId="me",
        maxResults=max_results
    ).execute()

    messages = results.get(
        "messages",
        []
    )

    emails = []

    for message in messages:

        data = service.users().messages().get(
            userId="me",
            id=message["id"],
            format="metadata",
            metadataHeaders=[
                "From",
                "Subject",
                "Date"
            ]
        ).execute()

        headers = data.get(
            "payload",
            {}
        ).get(
            "headers",
            []
        )

        email = {}

        for header in headers:

            name = header["name"]
            value = header["value"]

            if name == "From":
                email["from"] = value

            elif name == "Subject":
                email["subject"] = value

            elif name == "Date":
                email["date"] = value

        emails.append(email)

    return emails


if __name__ == "__main__":

    print("Connecting to Gmail...")

    emails = get_recent_emails(5)

    print()
    print("Recent emails:")
    print("=" * 50)

    for email in emails:

        print(
            f"From: {email.get('from', 'Unknown')}"
        )

        print(
            f"Subject: {email.get('subject', 'No subject')}"
        )

        print(
            f"Date: {email.get('date', 'Unknown')}"
        )

        print("-" * 50)