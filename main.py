import requests
from config import HF_API_KEY
from colorama import Fore, Style, init
import time

# Initialize colorama
init(autoreset=True)

# Default model (more stable than pegasus-xsum)
DEFAULT_MODEL = "facebook/bart-large-cnn"


def build_api_url(model_name):
    # UPDATED Hugging Face endpoint
    return f"https://router.huggingface.co/hf-inference/models/{model_name}"


def query(payload, model_name=DEFAULT_MODEL):
    """
    Sends a POST request to Hugging Face Router API safely
    """
    api_url = build_api_url(model_name)

    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=30)
    except requests.exceptions.RequestException as e:
        print(Fore.RED + f"❌ Network error: {e}")
        return None

    # Handle HTTP errors
    if response.status_code != 200:
        print(Fore.RED + f"❌ HTTP Error {response.status_code}")
        print(Fore.RED + f"Response:\n{response.text}")
        return None

    # Handle empty response
    if not response.text.strip():
        print(Fore.RED + "❌ Empty response from Hugging Face API")
        return None

    # Safely parse JSON
    try:
        return response.json()
    except ValueError:
        print(Fore.RED + "❌ Response is not valid JSON")
        print(Fore.RED + f"Raw response:\n{response.text}")
        return None


def summarize_text(text, min_length, max_length, model_name=DEFAULT_MODEL):
    payload = {
        "inputs": text,
        "parameters": {
            "min_length": min_length,
            "max_length": max_length
        }
    }

    print(Fore.BLUE + Style.BRIGHT +
          f"\n🤖 Performing AI summarization using model: {model_name}")

    result = query(payload, model_name=model_name)

    if result is None:
        return None

    # Expected Hugging Face response format
    if isinstance(result, list) and result and "summary_text" in result[0]:
        return result[0]["summary_text"]

    # Handle model-loading message
    if isinstance(result, dict) and "error" in result:
        print(Fore.RED + f"❌ API Error: {result['error']}")
        return None

    print(Fore.RED + f"❌ Unexpected response format:\n{result}")
    return None


if __name__ == "__main__":

    # User greeting
    print(Fore.YELLOW + Style.BRIGHT + "👋 Hi there! What's your name?")
    user_name = input("Your name: ").strip() or "User"

    print(Fore.GREEN + f"\nWelcome, {user_name}! Let's summarize some text ✨")

    # Text input
    print(Fore.YELLOW + Style.BRIGHT + "\nEnter the text you want to summarize:")
    user_text = input("> ").strip()

    if not user_text:
        print(Fore.RED + "❌ No text provided. Exiting.")
        exit()

    # Model choice
    print(Fore.YELLOW +
          "\nEnter model name (leave blank for default):")
    print("Recommended: facebook/bart-large-cnn")

    model_choice = input("Model: ").strip() or DEFAULT_MODEL

    # Style choice
    print(Fore.YELLOW + "\nChoose summarization style:")
    print("1. Standard (Quick & concise)")
    print("2. Enhanced (More detailed)")

    style_choice = input("Enter 1 or 2: ").strip()

    if style_choice == "2":
        min_length = 80
        max_length = 200
        print(Fore.BLUE + "✨ Using enhanced summarization...")
    else:
        min_length = 50
        max_length = 150
        print(Fore.BLUE + "⚡ Using standard summarization...")

    # Small delay for better UX
    time.sleep(1)

    # Generate summary
    summary = summarize_text(
        user_text,
        min_length,
        max_length,
        model_name=model_choice
    )

    if summary:
        print(Fore.GREEN + Style.BRIGHT +
              f"\n📄 AI Summary for {user_name}:\n")
        print(Fore.GREEN + summary)
    else:
        print(Fore.RED + "❌ Failed to generate summary.")
