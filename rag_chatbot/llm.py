import requests
import json
import config
from utils import get_logger

logger = get_logger(__name__)

class LocalOllamaLLM:
    def __init__(self):
        self.url = config.OLLAMA_API_URL
        self.model = config.OLLAMA_MODEL
        self.temperature = config.LLM_TEMPERATURE
        logger.info(f"Initialized LocalOllamaLLM with model '{self.model}' at {self.url}")
        
    def generate(self, prompt: str) -> str:
        """
        Calls the local Ollama instance's generate API with the specified prompt via Python requests.
        Ensures 100% offline generation with no external dependencies.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": self.temperature,
            "stream": False
        }
        
        try:
            logger.info("Sending prompt to local Ollama API...")
            response = requests.post(self.url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "").strip()
        except requests.exceptions.Timeout:
            logger.error("Request to Ollama timed out.")
            return "Error: Local LLM request timed out. Make sure Ollama is responding."
        except requests.exceptions.ConnectionError:
            logger.error("Could not connect to Ollama.")
            return f"Error connecting to local LLM. Is Ollama running on {self.url}?"
        except requests.exceptions.RequestException as e:
            logger.error(f"Error communicating with local LLM: {e}")
            return f"Error with local LLM: {str(e)}"
