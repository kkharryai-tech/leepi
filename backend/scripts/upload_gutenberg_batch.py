#!/usr/bin/env python3
"""Upload downloaded Gutenberg files in batches."""
import requests
import glob
import os
import time

files = sorted(glob.glob('downloads/gutenberg_*.txt'))
print(f'Found {len(files)} files to upload')

batch_size = 5
uploaded = 0
failed = 0

for i in range(0, len(files), batch_size):
    batch = files[i:i+batch_size]
    print(f'Uploading batch {i//batch_size + 1}/{(len(files) + batch_size - 1)//batch_size}...')
    
    files_to_upload = []
    for f in batch:
        files_to_upload.append(('files', (os.path.basename(f), open(f, 'rb'), 'text/plain')))
    
    try:
        response = requests.post('http://localhost:8000/api/documents/upload', files=files_to_upload, timeout=600)
        if response.status_code == 200:
            result = response.json()
            uploaded += result.get('successful', 0)
            failed += result.get('failed', 0)
            print(f'  Uploaded: {result.get("successful", 0)}, Failed: {result.get("failed", 0)}')
        else:
            print(f'  Error: {response.status_code}')
            failed += len(batch)
    except Exception as e:
        print(f'  Exception: {e}')
        failed += len(batch)
    finally:
        for _, (_, f, _) in files_to_upload:
            f.close()
    
    time.sleep(1)

print(f'\nTotal uploaded: {uploaded}, Total failed: {failed}')
