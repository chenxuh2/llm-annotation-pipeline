# %%
import sys
import os
from pathlib import Path
import csv

# --- 1. FIND THE PROJECT ROOT AUTOMATICALLY ---
# Try to find the path of the current file
try:
    # If running as a script
    current_path = Path(__file__).resolve()
except NameError:
    # If running in an Interactive Window / Jupyter
    current_path = Path(os.getcwd()).resolve()

# Walk up directory tree until we find the 'src' folder
root_path = current_path
while not (root_path / "src").exists():
    if root_path.parent == root_path:  # Hit filesystem root
        raise FileNotFoundError("Could not find the 'src' folder! Are you running this inside the repo?")
    root_path = root_path.parent

# --- 2. ADD ROOT TO PYTHON PATH ---
# Add it to the VERY START of the list (index 0) so it takes priority
if str(root_path) not in sys.path:
    sys.path.insert(0, str(root_path))
    print(f"✅ FIXED PATH. Project Root set to: {root_path}")

# --- 3. NOW IMPORT YOUR CODE ---
try:
    from src.extractor.core import TopicExtractor
    from langchain_community.chat_models import ChatOllama
    print("✅ Imports successful!")
except ImportError as e:
    print(f"❌ Still failing: {e}")


#%% 
# FIND DATA FILE
import pandas as pd
import random
from pathlib import Path

current_file_path = Path(__file__).resolve()                 # .../src
script_dir = current_file_path.parent

documents_dir = script_dir.parents[3]         # .../Documents

data_path = documents_dir / "PARSEL-local-BACKUP" / "conv_timeStamped_filtered.csv"
print(f"📂 Looking for data at: {data_path}")

# Alternative path for training data to test improved prompt 
train_data_path = documents_dir / "PARSEL-PC-local" / "annotation_sample_clean.csv"

# %%
# Load the CSV and do some quick summary stats 
raw_df = pd.read_csv(data_path)
print(f"✅ Loaded {len(raw_df)} rows of conversation data.")
print("Sample data:")
print(raw_df.head())

# 1. Get total unique conversations
num_conversations = raw_df['conversation_id'].nunique()
print(f"Total Unique Conversations: {num_conversations}")

# 2. Get number of turns (rows) per conversation
turns_per_conv = raw_df.groupby('conversation_id').size()

# Print a quick summary (Mean, Min, Max turns)
print("\n--- Turns per Conversation Stats ---")
print(turns_per_conv.describe())

# Optional: See the counts for the first 5 conversations
print("\n--- First 5 Conversations Turn Counts ---")
print(turns_per_conv.head())

# %%
# Load training data for reference 
train_df = pd.read_csv(train_data_path)
print(f"\n✅ Loaded {len(train_df)} rows of training data.")
print("Sample training data:")
print(train_df.head())

# %%
# --- CONFIGURATION ---
SEED = 42                # Set this once, and you get the exact same 20 convs every time
SAMPLE_SIZE = 5         # How many to explore
OUTPUT_FILENAME = "test_new_prompt.txt"

# %%
# --- HELPER FUNCTIONS ---

def get_formatted_turns(df, conv_id):
    """
    Extracts rows for one conversation and formats them for the extractor.
    Auto-detects whether to sort by 'start' time, 'Turn_Number', or Index.
    """
    # 1. Filter for this conversation
    subset = df[df['conversation_id'] == conv_id].copy()
    
    # 2. Smart Sorting: Determine which column to use for ordering
    if 'start' in subset.columns:
        # Production Case: Use the timestamp
        subset = subset.sort_values(by='start')
    elif 'Real_Turn_ID' in subset.columns:
        # Validation Case A: Use the original transcript ID
        subset = subset.sort_values(by='Real_Turn_ID')
    elif 'Turn_Number' in subset.columns:
        # Validation Case B: Use the relative turn number
        subset = subset.sort_values(by='Turn_Number')
    else:
        # Fallback: Trust the original row order (Index)
        subset = subset.sort_index()

    # 3. Format for the LLM
    turns = []
    # use enumerate(..., start=1) to ensure we always give the LLM 
    # a clean 1, 2, 3... sequence for its internal logic, 
    # even if the real IDs are discontinuous (like 41, 42, 45).
    for i, (_, row) in enumerate(subset.iterrows(), start=1):
        
        # Try to find the "Real" ID to display in the text prompt (for traceability)
        # If not found, fall back to the loop counter 'i'
        display_id = row.get('Real_Turn_ID', row.get('Turn_Number', i))
        
        turns.append({
            "turn_id": int(display_id),
            "speaker": str(row['speaker']),
            "text": str(row['text'])
        })
    
    return turns

def save_result_to_file(file_handle, conv_id, result):
    """Writes the extraction output to the text file in a readable format."""
    file_handle.write(f"\n{'='*50}\n")
    file_handle.write(f"CONVERSATION ID: {conv_id}\n")
    file_handle.write(f"{'='*50}\n")
    
    if not result.topics:
        file_handle.write("No distinct topics detected.\n")
        return

    for t in result.topics:
        # We format this to make it easy for YOU to scan visually
        file_handle.write(f"CATEGORY:  {t.category.upper()}\n")
        file_handle.write(f"SUB-TOPIC: {t.sub_topic}\n")
        file_handle.write(f"  -> Started at Turn {t.start_turn_id} by {t.initiator_speaker}\n")
        file_handle.write(f"{'-'*20}\n")

def init_csv_file(filepath):
    """Creates the CSV file and writes the header row."""
    # We use "w" to overwrite any old file from previous runs
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # These are the columns you requested
        writer.writerow(["Conversation_ID", "Start_Turn", "Speaker", "Category", "Sub_Topic"])

def save_result_to_csv(filepath, conv_id, result):
    """Appends the extraction results to the CSV file."""
    # We use "a" (append) so we don't delete data from previous iterations
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        for t in result.topics:
            writer.writerow([
                conv_id,
                t.start_turn_id,
                t.initiator_speaker,  # Matches your Pydantic model field
                t.category,
                t.sub_topic
            ])

# %%
# --- MAIN EXECUTION FLOW ---

# print("--- STARTING DISCOVERY RUN ---")
print("--- TESTING STRICT MODE ---")

# Select Random Sample (Reproducible)
random.seed(SEED) 
unique_ids = raw_df['conversation_id'].unique()
if len(unique_ids) > SAMPLE_SIZE:
    selected_ids = random.sample(list(unique_ids), SAMPLE_SIZE)
else:
    selected_ids = list(unique_ids)

print(f"🎲 Selected {len(selected_ids)} conversations for analysis.")
print(f"IDs: {selected_ids}")

# %%
# Initialize Engine
llm = ChatOllama(model="llama3", temperature=0, format="json")
extractor = TopicExtractor(llm, mode="strict")  # Use "exploration" for open-ended

# The Processing Loop
output_path = script_dir / OUTPUT_FILENAME
print(f"📝 Writing results to: {output_path}")

with open(output_path, "w", encoding="utf-8") as f:
    f.write(f"DISCOVERY RUN RESULTS\nDate: {pd.Timestamp.now()}\nSeed: {SEED}\n\n")
    
    for i, conv_id in enumerate(selected_ids, 1):
        print(f"[{i}/{SAMPLE_SIZE}] Analyzing {conv_id}...")
        
        try:
            # 1. Get Data
            turns = get_formatted_turns(raw_df, conv_id)
            if not turns:
                f.write(f"\n⚠️ Skipped {conv_id} (No turns found)\n")
                continue

            # 2. Run LLM
            # (This calls your core.py logic)
            result = extractor.run(turns)

            # 3. Save to File
            save_result_to_file(f, conv_id, result)
            
        except Exception as e:
            error_msg = f"❌ Error analyzing {conv_id}: {e}"
            print(error_msg)
            f.write(f"\n{error_msg}\n")

print(f"\n✅ DONE! Open '{OUTPUT_FILENAME}' to see your topics.")


# %%
# --- CONFIGURATION ---
TEST_MODE = False # <--- SET TO TRUE FIRST. Set to False for real run.
TXT_FILENAME = "production_results_readable.txt"
CSV_FILENAME = "production_results_219.csv"

# --- INITIALIZE ---
# 1. Clear/Create the files
with open(TXT_FILENAME, "w", encoding="utf-8") as f:
    f.write(f"RUN STARTED (Test Mode: {TEST_MODE})\n{'='*30}\n")

init_csv_file(CSV_FILENAME)

# 2. Select Data
if TEST_MODE:
    print("🧪 RUNNING TEST ON FIRST 5 CONVERSATIONS...")
    target_conversations = unique_ids[:5] # Only take the first 5
else:
    print(f"🚀 STARTING PRODUCTION RUN ON ALL {len(unique_ids)} CONVERSATIONS...")
    target_conversations = unique_ids # Take them all

# --- THE MAIN LOOP ---
for i, conv_id in enumerate(target_conversations):
    # 1. Prepare Text
    turns = get_formatted_turns(train_df, conv_id)
    # conversation_text = "\n".join([f"{t['turn_id']}: {t['speaker']}: {t['text']}" for t in turns])
    
    try:
        # 2. Run AI
        result = extractor.run(turns)
        
        # 3. Save to Text (Readable)
        with open(TXT_FILENAME, "a", encoding="utf-8") as f:
            save_result_to_file(f, conv_id, result)
            
        # 4. Save to CSV (Data)
        save_result_to_csv(CSV_FILENAME, conv_id, result)
        
        print(f"✅ [{i+1}/{len(target_conversations)}] {conv_id} finished.")

    except Exception as e:
        print(f"❌ Error on {conv_id}: {e}")

print("\n🏁 Run Complete!")

# %% 
# USE THIS CELL TO TEST NEW PROMPT WITH THE TRAINING DATASET 
# --- CONFIGURATION ---
TEST_MODE = False 
CSV_FILENAME = "production_results_train_data_prompt_V2.csv"

llm = ChatOllama(model="llama3", temperature=0, format="json")
extractor = TopicExtractor(llm, mode="strict")  # Use "exploration" for open-ended
# Inspect the actual message template inside the object
actual_prompt = extractor.prompt.messages[0].prompt.template

print("--- EXTRACTOR IS USING THIS ---")
print(actual_prompt)

unique_ids = train_df['conversation_id'].unique()
  
# --- INITIALIZE ---
# 1. Clear/Create the files
init_csv_file(CSV_FILENAME)

# 2. Select Data
if TEST_MODE:
    print("🧪 RUNNING TEST ON FIRST 5 CONVERSATIONS...")
    target_conversations = unique_ids[:5] # Only take the first 5
else:
    print(f"🚀 STARTING PRODUCTION RUN ON ALL {len(unique_ids)} CONVERSATIONS...")
    target_conversations = unique_ids # Take them all

# --- THE MAIN LOOP ---
for i, conv_id in enumerate(target_conversations):
    # 1. Prepare Text
    turns = get_formatted_turns(train_df, conv_id)
    # conversation_text = "\n".join([f"{t['turn_id']}: {t['speaker']}: {t['text']}" for t in turns])
    
    try:
        # 2. Run AI
        result = extractor.run(turns)
            
        # 3. Save to CSV (Data)
        save_result_to_csv(CSV_FILENAME, conv_id, result)
        
        print(f"✅ [{i+1}/{len(target_conversations)}] {conv_id} finished.")

    except Exception as e:
        print(f"❌ Error on {conv_id}: {e}")

print("\n🏁 Run Complete!")

# %%
