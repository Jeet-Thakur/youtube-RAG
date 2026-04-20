from youtube_transcript_api import YouTubeTranscriptApi


def get_youtube_transcript(video_id: str) -> str:

    ytt_api = YouTubeTranscriptApi()

    transcript_list = ytt_api.fetch(video_id)

    transcript = " ".join(
        chunk.text for chunk in transcript_list
    )

    return transcript