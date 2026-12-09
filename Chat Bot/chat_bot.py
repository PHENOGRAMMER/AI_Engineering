import dotenv
import os
from openai import OpenAI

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

    def bot(self, message):
        global total_tokens
        self.messages.append({
            "role": "user",
            "content": message
        })
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-120b',
            messages=self.messages)

        response_text = response.choices[0].message.content
        self.messages.append({
            "role": "assistant",
            "content": response_text
        })

        self.total_tokens += response.usage.total_tokens
        self.input_tokens += response.usage.prompt_tokens
        self.output_tokens += response.usage.completion_tokens

        return response_text

    def chat(self):
        while True:
            user_input = input(
                'Ask Something: (type "q" to terminate):').strip().lower()

            if user_input == 'q':
                print("Byee!")
                break

            bot_answer = self.bot(user_input)
            print(bot_answer)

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
