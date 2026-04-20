from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(transcript: str):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=75
    )

    chunks = splitter.create_documents([transcript])

    return chunks