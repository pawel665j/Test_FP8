import requests
import re
import html

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}

session = requests.Session()
session.headers.update(headers)

# Fetch the second wiki page (larger, more content)
url = 'https://deepwiki.com/shootthesound/Fizgig/4.2-krea-2-(mmdit)-architecture'
resp = session.get(url, timeout=30)
content = resp.text

# Extract all text content, removing HTML tags
# First, get content between specific tags
text_content = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL)
text_content = re.sub(r'<style[^>]*>.*?</style>', '', text_content, flags=re.DOTALL)
text_content = re.sub(r'<[^>]+>', ' ', text_content)
text_content = html.unescape(text_content)
text_content = re.sub(r'\s+', ' ', text_content).strip()

# Save to file
with open('wiki2_extracted.txt', 'w', encoding='utf-8') as f:
    f.write(text_content)

print(f'Extracted text length: {len(text_content)}')
print('First 5000 chars:')
print(text_content[:5000])
