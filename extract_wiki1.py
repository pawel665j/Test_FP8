import re
import html

# Read the raw HTML
with open('wiki1_raw.html', 'r', encoding='utf-8') as f:
    html_content = f.read()

# Find all code blocks - look for <pre> tags
pre_blocks = re.findall(r'<pre[^>]*>(.*?)</pre>', html_content, re.DOTALL | re.IGNORECASE)
print(f'Found {len(pre_blocks)} pre blocks')

for i, block in enumerate(pre_blocks[:10]):
    # Clean HTML tags from code
    clean = re.sub(r'<[^>]+>', ' ', block)
    clean = html.unescape(clean)
    clean = re.sub(r'\s+', ' ', clean)
    print(f'\n--- Pre block {i} (len={len(clean)}) ---')
    print(clean[:3000])
