"""
Configuration settings for the Autonomous Agent
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Configuration class for agent settings"""
    
    # API Keys
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    ANTHROPIC_ENDPOINT = os.getenv("ANTHROPIC_ENDPOINT")
    ANTHROPIC_DEPLOYMENT = os.getenv("ANTHROPIC_DEPLOYMENT")
    ANTHROPIC_VERSION = os.getenv("ANTHROPIC_VERSION", "2023-06-01")
    
    # Model Configuration
    MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-4-5-saarathi02")
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
    USE_AZURE = bool(os.getenv("ANTHROPIC_ENDPOINT"))  # Auto-detect Azure deployment
    
    # Agent Configuration
    MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "15"))
    AGENT_NAME = os.getenv("AGENT_NAME", "AutoAgent")
    VERBOSE = os.getenv("VERBOSE", "true").lower() == "true"
    
    # Search Configuration
    MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
    
    # Paths
    MEMORY_DIR = "agent_memory"
    CHECKPOINT_DIR = "checkpoints"
    LOGS_DIR = "logs"
    
    @classmethod
    def validate(cls):
        """Validate required configuration"""
        if not cls.ANTHROPIC_API_KEY:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Please set it in your .env file"
            )
        
        if cls.USE_AZURE:
            if not cls.ANTHROPIC_ENDPOINT:
                raise ValueError(
                    "ANTHROPIC_ENDPOINT not found. Required for Azure deployment."
                )
            if not cls.ANTHROPIC_DEPLOYMENT:
                raise ValueError(
                    "ANTHROPIC_DEPLOYMENT not found. Required for Azure deployment."
                )
        
        # Create necessary directories
        for dir_path in [cls.MEMORY_DIR, cls.CHECKPOINT_DIR, cls.LOGS_DIR]:
            os.makedirs(dir_path, exist_ok=True)
