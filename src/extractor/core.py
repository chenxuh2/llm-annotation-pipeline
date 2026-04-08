import json
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.language_models import BaseChatModel
from langchain_core.exceptions import OutputParserException
from src.extractor.prompts import SYSTEM_PROMPT_TEMPLATE, PROMPT_EXPLORATION, SYSTEM_PROMPT_IMPROVED, ALLOWED_CATEGORIES

# --- 1. DATA MODELS (The Contract) ---
# These define exactly what your "future package" expects as input/output.

class ConversationTurn(BaseModel):
    """Represents a single turn in the conversation."""
    turn_id: int
    speaker: str
    text: str

class TopicShift(BaseModel):
    """Represents a specific topic segment."""
    # The high-level category (e.g., "Personal Life", "Study Task", "Environment")
    category: str = Field(description="The high-level domain of the conversation.")
    
    # The specific topic (e.g., "Discussing recent vacation", "Asking about button functions")
    sub_topic: str = Field(description="The specific, fine-grained topic being discussed.")
    
    start_turn_id: int
    initiator_speaker: str

class ExtractionResult(BaseModel):
    """The final structured output from the LLM."""
    topics: List[TopicShift]

# --- 2. THE EXTRACTOR CLASS ---

# src/extractor/core.py
class TopicExtractor:
    def __init__(self, llm: BaseChatModel, mode="strict"):
        """
        Args:
            mode (str): 'strict' for production, 'exploration' for open-ended.
        """
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=ExtractionResult)

        # --- THE SWITCH ---
        if mode == "strict":
            # 1. Prepare Strict Prompt
            categories_str = ", ".join(ALLOWED_CATEGORIES)
            # Inject categories, leave format_instructions for later
            system_text = SYSTEM_PROMPT_TEMPLATE.replace("{category_list}", categories_str)
            print("🔧 Mode: STRICT (Using fixed categories)")
            
        else:
            # 2. Prepare Exploration Prompt
            system_text = PROMPT_EXPLORATION
            print("🧭 Mode: EXPLORATION (Open-ended discovery)")

        # --- BUILD TEMPLATE ---
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_text),
            ("user", "Analyze this conversation:\n{conversation_text}")
        ])

    # ... run() method stays the same ...

    def format_conversation(self, turns: List[dict]) -> str:
        """Helper to turn a list of dicts into a readable string for Llama3."""
        formatted_text = ""
        for turn in turns:
            # Validates input against our Pydantic model
            t = ConversationTurn(**turn) 
            formatted_text += f"Turn {t.turn_id} | Speaker {t.speaker}: {t.text}\n"
        return formatted_text

    def run(self, turns: List[dict]) -> ExtractionResult:
        """
        Modified 'run' that handles bad JSON formatting from Llama 3.
        """

        print("🔍 DEBUG: I am using the NEW code!")

        # 1. Prepare Data
        conversation_str = self.format_conversation(turns)
        
        # 2. Build Chain (WITHOUT the parser)
        # We only want the raw text back first
        chain = self.prompt | self.llm 
        
        # 3. Execute
        try:
            # Get the raw response object
            response = chain.invoke({
                "conversation_text": conversation_str,
                "format_instructions": self.parser.get_format_instructions()
            })
            
            # --- DEBUGGING: LOOK HERE ---
            raw_text = response.content
            print(f"DEBUG: Raw LLM Output:\n{raw_text}\n") 
            # ^ Uncomment the line above if you want to see the text in your terminal!

            # 4. Manual Cleaning Strategy
            # Clean up potential markdown code blocks (```json ... ```)
            cleaned_text = raw_text.strip()
            if cleaned_text.startswith("```"):
                # Remove first line (```json) and last line (```)
                cleaned_text = cleaned_text.split("\n", 1)[1].rsplit("\n", 1)[0]
            
            # 5. Parse to Dictionary
            try:
                data = json.loads(cleaned_text)
            except json.JSONDecodeError:
                print(f"❌ JSON Decode Error. Raw text was: {raw_text[:100]}...")
                return ExtractionResult(topics=[])

            # --- THE FIX: UNWRAP THE BOX ---
            # If Llama 3 put it inside "properties", take it out.
            if "properties" in data and "topics" in data["properties"]:
                print("🔧 Fixing Llama 3 'properties' wrapper...")
                data = data["properties"]
            
            # 6. Validate with Pydantic
            result = ExtractionResult(**data)
            return result

        except Exception as e:
            print(f"❌ Error during extraction: {e}")
            return ExtractionResult(topics=[])