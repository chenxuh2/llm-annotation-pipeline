#%%
import sys
import os

# 1. Get the path to the current file (scripts/test_pipeline.py)
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Go up one level to the Repository Root (so we can see 'src')
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# 3. Now we can import normally
from src.extractor.core import TopicExtractor

print("✅ Successfully connected to src!")

#%%
# test_pipeline.py
from langchain_community.chat_models import ChatOllama # Or ChatOpenAI, ChatGroq

# 1. SETUP: Connect to Llama3
# (Make sure you have 'ollama run llama3' running in a terminal if using Ollama)
llm = ChatOllama(model="llama3", temperature=0, format="json")

# 2. INITIALIZE: Load your new Extractor
extractor = TopicExtractor(llm, mode= "exploration")  # or "strict" for fixed categories

# 3. MOCK DATA: Create a fake conversation to test the logic
mock_conversation = [
    {"turn_id": 1, "speaker": "Alice", "text": "Hi Bob, did you see the game last night?"},
    {"turn_id": 2, "speaker": "Bob", "text": "Yeah, it was intense! That final goal was crazy."},
    {"turn_id": 3, "speaker": "Alice", "text": "Totally. Anyway, have you finished the Q3 report?"},
    {"turn_id": 4, "speaker": "Bob", "text": "Not yet, I am still waiting on the data from finance."},
]

# 4. RUN: Execute the pipeline
print("Analyzing conversation...")
results = extractor.run(mock_conversation)

# 5. VIEW: Print the structured output
# 5. VIEW: Print the structured output
print("\n--- Extracted Topics ---")

if results and results.topics:
    for topic in results.topics:
        # UPDATED: Use the new fields defined in core.py
        print(f"High-Level Category: {topic.category}") 
        print(f"Sub-Topic:           {topic.sub_topic}")
        print(f"  - Started at Turn: {topic.start_turn_id}")
        print(f"  - Initiated by:    {topic.initiator_speaker}")
        print("-" * 30)
else:
    print("No topics found or an error occurred.")



# %%
