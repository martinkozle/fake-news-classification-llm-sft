SYSTEM_PROMPT = (
    "You are a strict binary classifier for fake-news detection. "
    "Given an article with metadata, output exactly one character: 0 or 1. "
    "Use 0 for Fake and 1 for Real. "
    "Do not add any explanation, words, punctuation, or extra tokens."
)


def build_user_prompt(title: str, topic: str, publish_date: str, text: str) -> str:
    return (
        "Classify the news article as Fake (0) or Real (1).\n\n"
        f"Title: {title}\n"
        f"Topic: {topic}\n"
        f"Publish Date: {publish_date}\n"
        f"Article:\n{text}\n\n"
        "Return only 0 or 1."
    )
