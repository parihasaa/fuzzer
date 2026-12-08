
import os
import requests
from dotenv import load_dotenv
from requests.auth import HTTPBasicAuth

load_dotenv()

client_id = os.getenv("AUTH_CLIENT_ID")
client_secret = os.getenv("AUTH_CLIENT_SECRET")
refresh_token = os.getenv("AUTH_REFRESH_TOKEN")

if not all([client_id, client_secret, refresh_token]):
    raise ValueError("Missing Spotify OAuth credentials in .env")

# Exchange refresh token for access token
response = requests.post(
    "https://accounts.spotify.com/api/token",
    auth=HTTPBasicAuth(client_id, client_secret),
    data={
        "grant_type": "refresh_token",
        "refresh_token": refresh_token
    },
    timeout=20
)

print("Token refresh status:", response.status_code)

if response.status_code != 200:
    print("Refresh failed:", response.text)
    raise SystemExit(1)

token_data = response.json()
access_token = token_data["access_token"]

print("Access token received successfully.")

# Test user authentication
profile_response = requests.get(
    "https://api.spotify.com/v1/me",
    headers={"Authorization": f"Bearer {access_token}"},
    timeout=20
)

print("User profile status:", profile_response.status_code)

if profile_response.status_code == 200:
    print("Spotify user authentication successful.")
    print("Display name:", profile_response.json().get("display_name"))
else:
    print("Profile request failed:", profile_response.text)







