import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Set it in your environment or add it "
                "to a .env file."
            )

        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        self.messages = [
            {
                "role": "system",
                "content": '''Classify the sentiment of text as postive, negative or neutral.'''
            },
            {
                'role': 'user',
                'content': 'I alsolutely loved this restaurant!'
            },
            {
                'role': 'assistant',
                'content': 'positive'
            },
            {
                'role': 'user',
                'content': 'The wait time was way too long.'
            },
            {
                'role': 'assistant',
                'content': 'negative'
            },
            {
                'role': 'user',
                'content': 'It was an average experience, nothing special.'
            },
            {
                'role': 'assistant',
                'content': 'neutral'
            }
        ]


    def sentiment_analysis(self, text):
        labels = ['Finance', 'Health', 'Sport']
        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("Fitness activity are good for our body") 
    print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    main()
