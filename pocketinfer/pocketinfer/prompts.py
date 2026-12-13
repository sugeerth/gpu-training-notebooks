"""Prompts for measurements. TRAIN prompts produce the text the MTP heads learn from; EVAL prompts are held out."""

TRAIN = [
    "Explain how a refrigerator keeps food cold.", "Write a haiku about autumn leaves.",
    "What are three tips for learning a new language?", "Describe the water cycle for a ten-year-old.",
    "Write a short email asking a colleague to move a meeting to Friday.", "How does a bicycle stay upright?",
    "List five healthy breakfast ideas.", "Explain what a black hole is in simple words.",
    "Write a limerick about a cat who loves pizza.", "Summarize the plot of Romeo and Juliet in three sentences.",
    "What is the difference between weather and climate?", "Give me a recipe for pancakes.",
    "Explain recursion to a beginner programmer.", "Write a Python function that reverses a string.",
    "Why do we have seasons on Earth?", "Write a motivational message for someone starting a new job.",
    "How do vaccines work?", "Describe a sunset over the ocean.", "What is photosynthesis?",
    "Write a SQL query that counts orders per customer.", "Explain the rules of chess briefly.",
    "Write a thank-you note to a teacher.", "How do airplanes fly?", "What causes rainbows?",
    "Write a Python function that checks whether a number is prime.", "Explain what an API is.",
    "Give three reasons to exercise regularly.", "Write a short poem about the moon.",
    "How does the internet send data from one computer to another?", "Explain supply and demand.",
    "Write a bedtime story about a brave little turtle.", "What is machine learning?",
    "How do I make a good cup of coffee?", "Explain the difference between a list and a tuple in Python.",
    "Write a product description for a reusable water bottle.", "Why is the ocean salty?",
    "Describe how to plant a tomato seed.", "What does a compiler do?", "Explain gravity to a child.",
    "Write a JavaScript function that sums an array of numbers.",
]

EVAL = {
    "story": "Write a short story about a robot who learns to paint.",
    "explain": "Explain how the heart pumps blood through the body.",
    "list": "Give me a packing list for a weekend camping trip.",
    "code": "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
    "code edit": ("Rename the function to fib and add type hints. Return the full code.\n\n"
                  "def fibonacci(n):\n    if n < 2:\n        return n\n    a, b = 0, 1\n"
                  "    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n"),
    "summarize": ("Summarize this paragraph in two sentences.\n\nThe James Webb Space Telescope is the largest "
                  "optical telescope in space. Its high resolution and sensitivity allow it to view objects too "
                  "old, distant, or faint for the Hubble Space Telescope. This enables investigations across many "
                  "fields of astronomy and cosmology, such as observation of the first stars and the formation of "
                  "the first galaxies, and detailed atmospheric characterization of potentially habitable "
                  "exoplanets. The telescope was launched in December 2021 and began science operations in July "
                  "2022."),
}
