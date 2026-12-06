
import os
from pathlib import Path
from dotenv import load_dotenv


# Load .env from the project root.
# In Render, environment variables are supplied by the platform.
PROJECT_DIR = Path(__file__).resolve().parent

load_dotenv(PROJECT_DIR / ".env")


REQUIRED_ENV_VARS = [
    "GROQ_API_KEY",
    "DATABASE_URL",
    "TAVILY_API_KEY",
    "AVIATIONSTACK_API_KEY",
    "OPENWEATHER_API_KEY",
]


def validate_environment():

    missing_variables = []

    for variable in REQUIRED_ENV_VARS:
        value = os.getenv(variable)

        if not value or not value.strip():
            missing_variables.append(variable)

    if missing_variables:
        raise RuntimeError(
            "Missing required environment variables: "
            + ", ".join(missing_variables)
        )

    print("Application configuration validation successful.")

    return {
        variable: os.environ[variable]
        for variable in REQUIRED_ENV_VARS
    }


settings = validate_environment()
