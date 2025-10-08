from typing import Tuple

class MathAgent:
    def __init__(self):
        self.operations = {
            "add": self.add,
            "sum": self.add,
            "plus": self.add,
            "subtract": self.subtract,
            "minus": self.subtract,
            "difference": self.subtract,
            "multiply": self.multiply,
            "product": self.multiply,
            "times": self.multiply
        }

    def parse_prompt(self, prompt: str) -> Tuple[str, int, int]:
        prompt = prompt.lower()
        for keyword in self.operations:
            if keyword in prompt:
                numbers = [int(s) for s in prompt.split() if s.isdigit()]
                if len(numbers) >= 2:
                    return keyword, numbers[0], numbers[1]
        raise ValueError("Could not understand the prompt or find enough numbers.")

    def add(self, a: int, b: int) -> int:
        return a + b

    def subtract(self, a: int, b: int) -> int:
        return a - b

    def multiply(self, a: int, b: int) -> int:
        return a * b

    def respond(self, prompt: str) -> str:
        try:
            operation, a, b = self.parse_prompt(prompt)
        result = self.operations[operation]       return f"The result of {operation}ing {a} and {b} is {result}."
        except Exception as e:
            return f"Sorry, I couldn't process that: {str(e)}"

# Example usage
agent = MathAgent()
user_prompt = input("Enter your math request: ")
print(agent.respond(user_prompt))