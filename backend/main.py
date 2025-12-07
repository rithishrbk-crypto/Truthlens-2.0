from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from newspaper import Article, Config
from transformers import pipeline
from urllib.parse import urlparse

app = FastAPI()

# Allow frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Newspaper3k Configuration
np_config = Config()
np_config.browser_user_agent = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
np_config.request_timeout = 10


def extract_article(url: str) -> str:
    """Extract article text using ONLY newspaper3k."""
    article = Article(url, config=np_config)
    article.download()
    article.parse()
    return article.text or ""


# Load NLP models
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
sentiment_model = pipeline("sentiment-analysis")

KNOWN_MAINSTREAM = [
    "bbc.com",
    "reuters.com",
    "thehindu.com",
    "indianexpress.com",
    "ndtv.com",
    "theguardian.com",
    "nytimes.com",
]

KNOWN_TROLL = [
    "theonion.com",
    "clickhole.com",
]


class AnalyzeRequest(BaseModel):
    url: str


@app.get("/")
async def root():
    return {"message": "TruthLens API is running (simple mode)."}

@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    url = req.url.strip()

    if not url.startswith("http"):
        raise HTTPException(
            status_code=400,
            detail="Invalid URL. Must start with http or https."
        )

    parsed = urlparse(url)
    domain = parsed.netloc.replace("www.", "")

    # Extract article text using newspaper3k
    try:
        text = extract_article(url)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the article. The site may be blocking scrapers."
        )

    if not text:
        raise HTTPException(
            status_code=400,
            detail="No readable article content found. Use a direct article link."
        )

    if len(text.split()) < 50:
        raise HTTPException(
            status_code=400,
            detail="Article text is too short to analyze."
        )

    # Run Summary
    try:
        summary_raw = summarizer(
            text[:2500],
            max_length=140,
            min_length=40,
            do_sample=False
        )
        summary = summary_raw[0]['summary_text']
    except Exception:
        summary = "Summary could not be generated."

    # Run Sentiment
    sent_out = sentiment_model(text[:500])
    sentiment_label = sent_out[0]["label"]
    sentiment_score = round(float(sent_out[0]["score"]), 3)

    # Credibility Score
    base_score = 60

    if any(d in domain for d in KNOWN_MAINSTREAM):
        base_score += 20

    if any(d in domain for d in KNOWN_TROLL):
        base_score -= 25

    if sentiment_label == "NEGATIVE" and sentiment_score > 0.85:
        base_score -= 10

    caps_words = [w for w in text.split() if w.isupper() and len(w) > 3]
    if len(caps_words) > 10:
        base_score -= 10

    if "!!!" in text:
        base_score -= 10

    credibility = max(0, min(100, base_score))

    if credibility >= 75:
        cred_label = "Likely Reliable"
        color = "green"
    elif credibility >= 45:
        cred_label = "Mixed / Needs Caution"
        color = "yellow"
    else:
        cred_label = "Likely Unreliable / Clickbait"
        color = "red"

    return {
        "title": f"Article from {domain}",
        "domain": domain,
        "summary": summary,
        "sentiment": {
            "label": sentiment_label,
            "score": sentiment_score,
        },
        "credibility": {
            "score": credibility,
            "label": cred_label,
            "color": color,
        },
        "meta": {
            "url": url,
            "authors": [],
            "published_date": None,
            "top_image": None
        }
    }
