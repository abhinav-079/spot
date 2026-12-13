# Social Face Finder (YouTube)

A computer vision web app where a user uploads reference photos of a person and scans YouTube (search queries, channels, playlists, or direct video URLs) to find videos and exact timestamps where that person appears.

## Architecture

- **Face Detection & Alignment**: `MTCNN` (`facenet-pytorch`)
- **Face Embeddings**: `InceptionResnetV1` pretrained on `vggface2` (512-d L2-normalized embeddings + cosine similarity)
- **YouTube Discovery & Media Retrieval**: `yt-dlp` (works out-of-the-box without an API key) + optional YouTube Data API v3
- **Video Frame Sampling**: `OpenCV` (`cv2.VideoCapture`)
- **UI**: `Streamlit`

## Quickstart

```bash
cd /Users/shanmukha/Documents/social-face-finder
source .venv/bin/activate
streamlit run app.py
```

## Running Tests

```bash
cd /Users/shanmukha/Documents/social-face-finder
.venv/bin/pytest -v
```
# spot
