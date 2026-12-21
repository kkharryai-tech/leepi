#!/bin/bash
# Upload files one at a time
cd downloads
count=0
total=$(ls gutenberg_*.txt 2>/dev/null | wc -l)
echo "Uploading $total Gutenberg files..."

for f in gutenberg_*.txt; do
    if [ -f "$f" ]; then
        count=$((count + 1))
        echo "[$count/$total] Uploading $f..."
        curl -s -X POST "http://localhost:8000/api/documents/upload" \
            -F "files=@$f" \
            -o /dev/null -w "Status: %{http_code}\n"
        sleep 0.5
    fi
done
echo "Done! Uploaded $count files."
