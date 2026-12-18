import dotenv
import os
import time
from openai import OpenAI
from transformers import AutoTokenizer


dotenv.load_dotenv()


class Chat_Bot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [
            {
                "role": "system",
                "content": '''You are a helpful assistant, Your name is Pax. Intorduce yourself in the first message, Give short and helpful answers.'''
            }
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.iteration = 0


    def trim_messages(self, max_numbers=4):
        if len(self.messages) < max_numbers:
            return
        system_messages = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']

        trim_messages = other_messages[-max_numbers:]
        self.messages = [*system_messages, *trim_messages]


    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']
        
        early_messages, last_messages = (
            other_messages[0:5],
            other_messages[5:]
            )

        response = self.llm.chat.completions.create(
                    model='openai/gpt-oss-120b',
                    messages=[
                        {
                            "role": "system",
                            "content": "Summarize these messages concisely, keeping key facts and decisions."
                        }, *early_messages
                    ],
            )
        summarized_mesage = {
                    'role': 'system',
                    'content': f'''This is a summary of the five early messages:
                        {response.choices[0].message.content}'''
            }
        self.messages = [*system_messages, summarized_mesage, *last_messages]
        print("Summarization was successful")


    def bot(self, message):
        global total_tokens
        self.messages.append({
            "role": "user",
            "content": message
        })
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-120b',
            messages=self.messages,
            stream=True
            )
        
        response_text = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()

        self.messages.append({
            "role": "assistant",
            "content": response_text
        })

        self.trim_messages()
        self.summarize_messages()

        return response_text

    def chat(self):
        tokenizer_id = os.getenv("HF_TOKENIZER_ID", "bert-base-uncased")
        encoding = AutoTokenizer.from_pretrained(
            tokenizer_id,
            token=os.getenv("HF_TOKEN")
        )
        while True:
            self.iteration += 1
            
            user_input = input(
                'Ask Something: (type "q" to terminate):').strip().lower()

            if user_input == 'q':
                print("Byee!")
                break

            token_count = len(encoding.encode(user_input))

            if token_count > 15:
                print("Your input is too long. Try a shorter prompt")
                continue

            if self.total_tokens > 30000:
                print("Exceeded token limit")
                break

            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Total tokens used: {self.total_tokens}")

        print(f'$ {(self.output_tokens * 0.05 + self.output_tokens * 0.08)/1000000}')


def main():
    bot = Chat_Bot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
