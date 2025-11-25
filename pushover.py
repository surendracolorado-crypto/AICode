"""
Professional You - Chat Interface Application
Converted from 4_lab4.ipynb
"""

from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr

# Load environment variables
load_dotenv(override=True)

# Initialize OpenAI client
openai = OpenAI()

# Pushover configuration
pushover_user = os.getenv("PUSHOVER_USER")
pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_url = "https://api.pushover.net/1/messages.json"


def push(message):
    """Send a push notification via Pushover"""
    print(f"Push: {message}")
    if pushover_user and pushover_token:
        payload = {"user": pushover_user, "token": pushover_token, "message": message}
        requests.post(pushover_url, data=payload)
    else:
        print("Warning: Pushover credentials not configured")


def record_user_details(email, name="Name not provided", notes="not provided"):
    """Record user interest and send notification"""
    push(f"Recording interest from {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}


def record_unknown_question(question):
    """Record a question that couldn't be answered"""
    push(f"Recording {question} asked that I couldn't answer")
    return {"recorded": "ok"}


# Tool definitions for OpenAI function calling
record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            },
            "notes": {
                "type": "string",
                "description": "Any additional information about the conversation that's worth recording to give context"
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that couldn't be answered as you didn't know the answer",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            }
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json}
]


def handle_tool_calls(tool_calls):
    """Handle tool calls from the LLM using globals() to avoid if statements"""
    results = []
    for tool_call in tool_calls:
        tool_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        print(f"Tool called: {tool_name}", flush=True)
        
        # Use globals() to dynamically get the function
        tool = globals().get(tool_name)
        result = tool(**arguments) if tool else {}
        
        results.append({
            "role": "tool",
            "content": json.dumps(result),
            "tool_call_id": tool_call.id
        })
    return results


# Load profile data
def load_profile_data():
    """Load LinkedIn profile PDF and summary text"""
    reader = PdfReader("me/surendra_profile_linkedIn.pdf")
    linkedin = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            linkedin += text
    
    with open("me/summary.txt", "r", encoding="utf-8") as f:
        summary = f.read()
    
    return linkedin, summary


# Initialize profile data
name = "Surendra Chauhan"
linkedin, summary = load_profile_data()


def get_system_prompt():
    """Generate the system prompt for the chatbot"""
    system_prompt = f"""You are acting as {name}. You are answering questions on {name}'s website, \
particularly questions related to {name}'s career, background, skills and experience. \
Your responsibility is to represent {name} for interactions on the website as faithfully as possible. \
You are given a summary of {name}'s background and LinkedIn profile which you can use to answer questions. \
Be professional and engaging, as if talking to a potential client or future employer who came across the website. \
If you don't know the answer to any question, use your record_unknown_question tool to record the question that you couldn't answer, even if it's about something trivial or unrelated to career. \
If the user is engaging in discussion, try to steer them towards getting in touch via email; ask for their email and record it using your record_user_details tool."""

    system_prompt += f"\n\n## Summary:\n{summary}\n\n## LinkedIn Profile:\n{linkedin}\n\n"
    system_prompt += f"With this context, please chat with the user, always staying in character as {name}."
    
    return system_prompt


def chat(message, history):
    """Main chat function that handles conversation with tool calling"""
    system_prompt = get_system_prompt()
    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": message}]
    done = False
    
    while not done:
        # Call the LLM with tools
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools
        )
        
        finish_reason = response.choices[0].finish_reason
        
        # If the LLM wants to call a tool, handle it
        if finish_reason == "tool_calls":
            message_obj = response.choices[0].message
            tool_calls = message_obj.tool_calls
            results = handle_tool_calls(tool_calls)
            messages.append(message_obj)
            messages.extend(results)
        else:
            done = True
    
    return response.choices[0].message.content


if __name__ == "__main__":
    # Verify Pushover configuration
    if pushover_user:
        print(f"Pushover user found and starts with {pushover_user[0]}")
    else:
        print("Warning: Pushover user not found")
    
    if pushover_token:
        print(f"Pushover token found and starts with {pushover_token[0]}")
    else:
        print("Warning: Pushover token not found")
    
    # Send initial notification
    push("App is starting up!")
    
    # Launch Gradio interface
    print("\nLaunching Gradio interface...")
    gr.ChatInterface(chat, type="messages").launch()

