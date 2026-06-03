from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredURLLoader
)
import re

from youtube_transcript_api import YouTubeTranscriptApi
from langchain.schema import Document

# ---------------------------
# PDF
# ---------------------------

def load_pdf(pdf_path):

    loader = PyPDFLoader(pdf_path)

    docs = loader.load()

    return docs


# ---------------------------
# YOUTUBE
# ---------------------------


from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document


def extract_video_id(url):
    if "watch?v=" in url:
        return url.split("watch?v=")[1].split("&")[0]

    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]

    raise ValueError("Invalid YouTube URL")


def load_youtube(url):

    video_id = extract_video_id(url)

    try:
        ytt_api = YouTubeTranscriptApi()

        transcript = ytt_api.fetch(
            video_id,
            languages=["en"]
        )

        text = " ".join(
            snippet.text
            for snippet in transcript
        )

        docs = [
            Document(
                page_content=text,
                metadata={
                    "source": url,
                    "video_id": video_id
                }
            )
        ]

        return docs

    except Exception as e:
        raise Exception(
            f"Unable to fetch transcript: {str(e)}"
        )

# ---------------------------
# WEBSITE
# ---------------------------

def load_website(url):

    loader = UnstructuredURLLoader(
        urls=[url],
        ssl_verify=False,
        headers={
            "User-Agent":
            "Mozilla/5.0"
        }
    )

    docs = loader.load()

    return docs