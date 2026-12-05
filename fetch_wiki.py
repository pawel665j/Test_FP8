import requests
import gzip
import io

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
}

session = requests.Session()
session.headers.update(headers)

# Fetch both pages
urls = [
    ('https://deepwiki.com/krea-ai/krea-2/2.2-mmdit-transformer-(mmdit.py)', 'wiki1_raw.html'),
    ('https://deepwiki.com/shootthesound/Fizgig/4.2-krea-2-(mmdit)-architecture', 'wiki2_raw.html')
]

for url, filename in urls:
    resp = session.get(url, timeout=30)
    print(f'URL: {url}')
    print(f'Status: {resp.status_code}')
    print(f'Content-Type: {resp.headers.get("content-type")}')
    print(f'Content-Encoding: {resp.headers.get("content-encoding")}')
    print(f'Length: {len(resp.content)}')
    
    # Save raw bytes
    with open(filename, 'wb') as f:
        f.write(resp.content)
    
    # Try to decode
    try:
        text = resp.text
        print(f'Decoded length: {len(text)}')
        # Save decoded text
        with open(filename.replace('.html', '.txt'), 'w', encoding='utf-8') as f:
            f.write(text)
    except Exception as e:
        print(f'Decode error: {e}')
    
    print('---')
