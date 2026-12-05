import requests
import json

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'application/json',
    'Accept-Language': 'en-US,en;q=0.5',
}

session = requests.Session()
session.headers.update(headers)

# Try the API endpoint for wiki content
api_url = 'https://deepwiki.com/api/pages/shootthesound/Fizgig/4.2-krea-2-(mmdit)-architecture'
try:
    resp = session.get(api_url, timeout=30)
    print(f'API Status: {resp.status_code}')
    print(f'Content-Type: {resp.headers.get("content-type")}')
    print(f'Length: {len(resp.text)}')
    print(resp.text[:5000])
except Exception as e:
    print(f'API Error: {e}')

# Also try the markdown/raw content endpoint
print('\n--- Trying markdown endpoint ---')
md_url = 'https://deepwiki.com/api/markdown/shootthesound/Fizgig/4.2-krea-2-(mmdit)-architecture'
try:
    resp = session.get(md_url, timeout=30)
    print(f'MD Status: {resp.status_code}')
    print(f'Length: {len(resp.text)}')
    print(resp.text[:5000])
except Exception as e:
    print(f'MD Error: {e}')
