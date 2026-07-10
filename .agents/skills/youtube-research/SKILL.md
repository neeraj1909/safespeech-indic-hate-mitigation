---
name: youtube-research
description: Deep research YouTube videos on a given topic. Searches broadly, extracts metadata and comments with yt-dlp, then curates a ranked playlist with rationale and download commands in a Markdown file. Use when asked to find YouTube videos on any topic.
---

## YouTube Video Research Skill

Find, analyze, and curate YouTube videos on a given topic. Produces a Showboat-style Markdown document with ranked recommendations, rationale, viewer comments, and ready-to-run download commands.

### Tools

- **`uvx yt-dlp`** — YouTube metadata extraction, comment downloading, video downloading
- **`uvx showboat`** — Build the output document incrementally with `showboat init` and `showboat note`
- **Playwright MCP / `uvx rodney`** — Fallback only if yt-dlp search fails

### Workflow

#### Phase 1: Scope & Extract Topics

1. Read the source material the user references (guide folders, book directories, existing docs).
2. Extract **search topics** — the concrete subjects to search YouTube for.
3. Extract **authors/sources** — named people, organizations, or channels to search for directly.

#### Phase 2: Wide Search (Breadth)

Use `yt-dlp --flat-playlist` to search YouTube broadly. Run multiple searches in parallel:

```bash
# Search by topic (10 results each)
uvx yt-dlp --flat-playlist --print "%(id)s | %(title)s | %(view_count)s | %(duration)s | %(channel)s" \
  "ytsearch10:<topic query>" 2>/dev/null

# Search by author/source name
uvx yt-dlp --flat-playlist --print "%(id)s | %(title)s | %(view_count)s | %(duration)s | %(channel)s" \
  "ytsearch10:<author name> <topic keywords>" 2>/dev/null
```

**Run as many searches as needed** — typically 10-15 parallel searches covering all topics and authors. This is the breadth phase; cast a wide net.

#### Phase 3: Deep Analysis (Depth)

For the top candidate videos (by view count, authority, relevance), extract detailed metadata:

```bash
# Get full metadata for a single video
uvx yt-dlp --skip-download --print-json "https://www.youtube.com/watch?v=<ID>" 2>/dev/null | \
  python3 -c "
import json, sys
d = json.load(sys.stdin)
print(f'TITLE: {d[\"title\"]}')
print(f'CHANNEL: {d[\"channel\"]}')
print(f'VIEWS: {d.get(\"view_count\",\"?\")}')
print(f'DURATION: {d.get(\"duration_string\",\"?\")}')
print(f'UPLOAD: {d.get(\"upload_date\",\"?\")}')
print(f'LIKES: {d.get(\"like_count\",\"?\")}')
print(f'DESC: {d.get(\"description\",\"\")[:500]}')
"
```

For the most promising videos, also download comments:

```bash
# Download comments (top 15) into a JSON file
uvx yt-dlp --skip-download --write-comments \
  --extractor-args "youtube:max_comments=15,all,5,all" \
  -o "/tmp/yt-comments/%(id)s" "https://www.youtube.com/watch?v=<ID>" 2>&1

# Parse and display comments
python3 -c "
import json
with open('/tmp/yt-comments/<ID>.info.json') as f:
    d = json.load(f)
for c in d.get('comments', [])[:10]:
    text = c.get('text', '')[:200].replace('\n', ' ')
    print(f'  👤 {c.get(\"author\",\"?\")} ({c.get(\"like_count\",0)}👍): {text}')
"
```

#### Phase 4: Curate & Rank

Select **20-50 videos** (minimum 20) based on:

1. **Relevance** to the user's source material topics
2. **Authority** — prefer medical professionals, named authors, official channels
3. **View count & engagement** — higher views and meaningful comments
4. **Practical value** — actionable techniques and demonstrations over talking heads
5. **Deduplication** — avoid covering the same ground twice

Organize videos into logical sections mirroring the source material's structure, and assign a watch order with `01-`, `02-`, etc. prefixes.

#### Phase 5: Build the Document

```bash
# Initialize
uvx showboat init <output-file>.md "<Title>"

# Add methodology section
uvx showboat note <output-file>.md "<methodology text>"

# Add each section with video entries
uvx showboat note <output-file>.md "<section with video entries>"

# Add download commands
uvx showboat note <output-file>.md "<download commands>"

# Add summary statistics
uvx showboat note <output-file>.md "<summary table>"
```

### Output Format

Each video entry should include:

```markdown
#### NN. <Video Title>
- **URL:** https://www.youtube.com/watch?v=<ID>
- **Channel:** <channel name> (<credentials if known>)
- **Views:** <count> | **Duration:** <time> | **Uploaded:** <date>
- **Why:** <2-3 sentences explaining why this video was selected and how it relates to the source material>
- **Source/Book:** <if video features or relates to a specific book/author>
```

### Download Commands Section

Always include a download section with numbered filenames:

```bash
mkdir -p <topic>-videos && cd <topic>-videos

# Individual downloads with descriptive filenames
uvx yt-dlp -f "bestvideo[height<=1080]+bestaudio/best[height<=1080]" \
  --merge-output-format mp4 \
  -o "01-<descriptive-name>.%(ext)s" \
  "https://www.youtube.com/watch?v=<ID>"

# Batch download alternative
cat > urls.txt << 'EOF'
https://www.youtube.com/watch?v=...
EOF
uvx yt-dlp -f "bestvideo[height<=1080]+bestaudio/best[height<=1080]" \
  --merge-output-format mp4 \
  -o "%(autonumber)02d-%(title)s.%(ext)s" \
  -a urls.txt
```

### Summary Table

End with a statistics table:

```markdown
| Category | Videos | Total Watch Time |
|----------|--------|------------------|
| <Section> | N | ~X min |
| **TOTAL** | **N** | **~X hr Y min** |
```

### Rules

- **No screenshots** — this skill focuses on metadata and text extraction, not visual capture.
- **Always clean up** temp files (`/tmp/yt-comments/`) when done.
- **Update README.md** table of contents if a new file was created.
- **Source attribution** — note channel credentials (MD, RN, CNM, doula, etc.) when available.
- **Notable comments** — include 3-5 standout viewer comments that validate the video's usefulness.
- **Parallel execution** — run independent yt-dlp searches simultaneously for speed.
