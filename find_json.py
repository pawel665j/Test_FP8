import requests
import re
import json

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}

session = requests.Session()
session.headers.update(headers)

# Fetch the page
url = 'https://deepwiki.com/shootthesound/Fizgig/4.2-krea-2-(mmdit)-architecture'
resp = session.get(url, timeout=30)
html_content = resp.text

# Look for JSON data embedded in script tags
# Next.js often uses __NEXT_DATA__
next_data = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html_content, re.DOTALL)
if next_data:
    print('Found __NEXT_DATA__')
    data = json.loads(next_data.group(1))
    print(json.dumps(data, indent=2)[:10000])
else:
    print('No __NEXT_DATA__ found')
    
# Look for any JSON-like content
json_patterns = [
    r'window\.__INITIAL_STATE__\s*=\s*(\{.*?\});',
    r'window\.__DATA__\s*=\s*(\{.*?\});',
    r'"content":"(.*?)"',
]

for pattern in json_patterns:
    matches = re.findall(pattern, html_content, re.DOTALL)
    if matches:
        print(f'Found pattern: {pattern}')
        print(matches[0][:2000])

# Also look for fetch/axios calls in the HTML
fetch_patterns = [
    r'fetch\(["\']([^"\']+)["\']',
    r'axios\.get\(["\']([^"\']+)["\']',
]

for pattern in fetch_patterns:
    matches = re.findall(pattern, html_content)
    if matches:
        print(f'Found fetch pattern: {pattern}')
        for m in matches[:5]:
            print(f'  URL: {m}')
