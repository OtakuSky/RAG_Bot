import ollama
import json

class LocalAI:
    def __init__(self, model_name="llama3.1"):
        self.model = model_name

    def get_response(self, user_prompt, system_prompt="You are a helpful AI assistant."):
        """Standard chat response"""
        try:
            print(f"--- Querying Model: {self.model} ---")
            response = ollama.chat(
                model=self.model,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt},
                ],
                options = {
                    "temperature": 0.0,      # No randomness
                    "seed": 42,             # Reproducible results
                    "top_p": 1.0,           # Take all top probabilities (since temp is 0)
                    "repeat_penalty": 1.1,  # Prevent code loops
                    }
            )
            return response['message']['content']
        except Exception as e:
            return f"Error: {str(e)}"

    def get_json_response(self, user_prompt, system_prompt):
        """Forces the model to return a JSON object (very common in interviews)"""
        system_prompt += " Output ONLY valid raw JSON. Do not include markdown tags like ```json."
        
        raw_output = self.get_response(user_prompt, system_prompt)
        
        # Basic cleanup in case the model includes extra text or markdown
        try:
            # Finding the first '{' and last '}' to handle model "chatter"
            start = raw_output.find('{')
            end = raw_output.rfind('}') + 1
            json_str = raw_output[start:end]
            return json.loads(json_str)
        except Exception:
            return {"error": "Failed to parse JSON", "raw": raw_output}

    def get_sensitive_intent(self, masked_user_message: str) -> dict:
        """
        Uses llama3.1 to classify whether the user is asking to view, retrieve, or
        confirm sensitive data (Aadhar, PAN, account number). Returns yes/no JSON.

        Args:
            masked_user_message: The user message (prefer PII-masked for privacy).

        Returns:
            dict with keys: is_sensitive_request (bool), data_type (str | None).
            data_type is one of "aadhar", "pan", "account_number", or null.
        """
        system_prompt = """You are a strict classifier for a bank chatbot. Your job is to decide if the user is asking to VIEW, RETRIEVE, CONFIRM, or SEE any of the following sensitive data: Aadhar number, PAN number, or bank account number. General questions about "what is Aadhar" or "how to update PAN" are NOT requests for their actual data. Only classify as sensitive when the user clearly wants their own Aadhar/PAN/account number value disclosed.
Output ONLY valid raw JSON with exactly these keys: "is_sensitive_request" (boolean) and "data_type" (string or null). data_type must be one of: "aadhar", "pan", "account_number", or null. Use null when is_sensitive_request is false. Do not include markdown or any text outside the JSON."""

        # Use llama3.1 for this classification (per agent best practices)
        original_model = self.model
        self.model = "llama3.1"
        try:
            raw_output = self.get_response(masked_user_message, system_prompt)
        finally:
            self.model = original_model

        try:
            start = raw_output.find("{")
            end = raw_output.rfind("}") + 1
            json_str = raw_output[start:end]
            out = json.loads(json_str)
            is_sensitive = out.get("is_sensitive_request", False)
            if isinstance(is_sensitive, str):
                is_sensitive = is_sensitive.lower() in ("true", "yes", "1")
            data_type = out.get("data_type")
            if data_type is not None and data_type not in ("aadhar", "pan", "account_number"):
                data_type = None
            return {"is_sensitive_request": bool(is_sensitive), "data_type": data_type}
        except Exception:
            return {"is_sensitive_request": False, "data_type": None}

# --- QUICK TEST RUN ---
if __name__ == "__main__":
    # You can easily swap models here: "phi3", "mistral", or "llama3.1"
    ai = LocalAI(model_name="llama3.1") 

    # 1. Simple Text Example
    print(ai.get_response("Explain the benefit of 4-bit quantization."))

    # 2. Structured Data Example (Common Interview Task)
    user_task = "Extract name: Vandan, Role: AI Engineer into a JSON."
    sys_task = "You are a data extraction tool."
    print(ai.get_json_response(user_task, sys_task))
