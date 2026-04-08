# Hierarchical Topic Annotator (Llama 3)

This tool uses a local LLM (Llama 3 via Ollama) to perform hierarchical topic segmentation on conversation logs. It analyzes conversation turns and segments them into high-level **Categories** and fine-grained **Sub-topics**.

## 🚀 Key Features
* **Dual-Mode Engine:**
    * **Exploration Mode:** Open-ended topic discovery (useful for finding new themes).
    * **Strict Mode:** Enforces a fixed codebook of categories (e.g., `Current_Experiment_Task`, `Socializing`) with an "Escape Hatch" for outliers.
* **Turn-Level Precision:** Identifies the exact `start_turn_id` and `speaker` for every topic shift.
* **Privacy-First:** Runs entirely locally using Ollama; no data is sent to external APIs.

## 🛠️ Installation

1.  **Prerequisites:**
    * Python 3.10+
    * [Ollama](https://ollama.com/) installed and running (`ollama serve`).
    * Llama 3 model pulled: `ollama pull llama3`

2.  **Setup Environment:**
    ```bash
    # Install dependencies
    pip install -r requirements.txt
    # OR if using Poetry
    poetry install
    ```

## 📂 Project Structure
```text
src/
├── extractor/
│   ├── core.py       # Main Logic (TopicExtractor class)
│   └── prompts.py    # The "Codebook" (Categories & Definitions)
├── analysis/
|   ├── analysis_test.py # Script for testing/running analysis
|   └── ...
Scripts/
├── test_pipeline.py # A minimal working sample to see how the extractor works 
```

## 📖 How to Run
1. **The Codebook (Configuration)**
To modify the allowed categories or definitions, edit: src/extractor/prompts.py

2. **Running the Annotation**
The main script can be toggled between modes.
 - Option A: Strict Mode (Production) Used for final annotation. Forces topics into the defined taxonomy.

```Python
# In your script:
extractor = TopicExtractor(llm, mode="strict")
```

- Option B: Exploration Mode (Discovery) Used for sampling data to find new themes.

```Python
# In your script: 
extractor = TopicExtractor(llm, mode="exploration")
```
3. **Minimal Working Example**
Run test_pipeline.py in Scripts/ to see a minimal working example. 

## 📊 Output Format
The tool generates a CSV or structured Text output containing:

Conversation_ID

Topic_Category (e.g., "Technical_Platform_Issues")

Sub_Topic (e.g., "Microphone not working")

Start_Turn (Index of the turn where the topic began)

Last Updated: Dec 28, 2025

## 🛠️ Development Note: 
Parts of this codebase were refactored and generated with the assistance of AI coding tools (Gemini 3 Pro) to ensure modularity. All code scripts have been validated. 