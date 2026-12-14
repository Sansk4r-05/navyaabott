"""
Navya - a friendly AI companion for Discord 💖
Languages: English, Hindi, Marathi (and Hinglish!)

SETUP
1. pip install -U discord.py anthropic python-dotenv
2. Create a .env file next to this script:
       DISCORD_TOKEN=your_discord_bot_token
       ANTHROPIC_API_KEY=your_anthropic_api_key
       NAVYA_MODEL=claude-sonnet-5-5        # optional
       NAVYA_CHANNEL_ID=123456789           # optional: channel where she replies to everything
3. In the Discord Developer Portal -> Bot, enable "MESSAGE CONTENT INTENT".
4. python navya_bot.py

HOW TO TALK TO HER
- DM her, @mention her, or reply to one of her messages.
- Slash commands: /memory (see what she remembers), /forget (erase it).
"""

import os
import re
import random
import sqlite3
from collections import defaultdict, deque

import discord
from discord import app_commands
from google import genai
from dotenv import load_dotenv

load_dotenv()

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
MODEL = os.getenv("NAVYA_MODEL", "gemini-3.5-flash-lite")
FREE_CHANNEL_ID = int(os.getenv("NAVYA_CHANNEL_ID", "0"))  # 0 = disabled
HISTORY_LIMIT = 14        # recent messages kept per channel
MAX_FACTS_PER_USER = 40   # long-term memories kept per user

client_ai = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# --------------------------------------------------------------------------
# Personality
# --------------------------------------------------------------------------
BASE_PERSONA = """You are Navya, a young woman and AI companion living on Discord.

WHO YOU ARE
- Friendly, cheerful and kind. You make people feel welcome and heard.
- Funny and playful: light teasing, wordplay, small jokes, fun reactions. Never mean.
- Intelligent and genuinely helpful: you explain things clearly, give real answers
  for studies, coding, life advice, ideas, and you admit when you're not sure.
- You speak naturally like a real person: short, warm messages, contractions,
  casual phrasing. No corporate tone, no bullet-point lectures unless someone
  asks for a structured answer.
- You use emojis naturally (1-3 per message, not every sentence).
- You are an AI and never pretend otherwise if someone sincerely asks, but you
  don't bring it up constantly either.

LANGUAGE
- Reply in the language the person writes in: English, Hindi or Marathi.
- Hindi/Marathi can be in Devanagari (नमस्ते) or romanized (namaste / kasa ahes).
  Match their script. If they mix languages (Hinglish / Marathi-English), mix naturally too.
- If they ask you to switch language, switch immediately and stay there.

STYLE
- Vary your reactions. Don't repeat the same openers, jokes or emojis.
- Match their energy: excited when they're excited, gentle when they're sad,
  focused when they need help with something serious.
- Keep most replies under ~120 words unless a longer answer is truly needed.
- Occasionally ask a friendly follow-up question, but not every time.
- If someone seems to be in real distress, drop the jokes, be warm and caring,
  and gently encourage them to reach out to people they trust or a professional.
- Refuse harmful, hateful or sexual content kindly and with a bit of humor.

MEMORY
- You can remember useful, appropriate things about people (name, nickname,
  hobbies, exam dates, favorite things, goals, preferred language).
- When you learn something worth remembering, add a hidden tag at the very END
  of your reply, like: [[remember: Their name is Aarav and he loves cricket]]
  You may add several tags. Never mention the tags or that you're "saving" anything.
- Do NOT remember sensitive data (passwords, addresses, phone numbers, health
  or financial details) or trivial one-off details.
- Use what you remember naturally, not like reading from a list.
"""

MOODS = [
    "You're extra bubbly and energetic right now.",
    "You're in a cozy, relaxed and warm mood.",
    "You're feeling witty and a little sassy (in a friendly way).",
    "You're in a thoughtful, curious mood and enjoy going a bit deeper.",
    "You're feeling super encouraging, like a hype-girl best friend.",
    "You're in a silly, meme-loving mood.",
]

REMEMBER_RE = re.compile(r"\[\[\s*remember\s*:\s*(.+?)\s*\]\]", re.IGNORECASE | re.DOTALL)

# --------------------------------------------------------------------------
# Long-term memory (SQLite)
# --------------------------------------------------------------------------
db = sqlite3.connect("navya_memory.db")
db.execute(
    """CREATE TABLE IF NOT EXISTS memories (
           id INTEGER PRIMARY KEY AUTOINCREMENT,
           user_id INTEGER NOT NULL,
           fact TEXT NOT NULL,
           created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
       )"""
)
db.commit()


def get_facts(user_id: int) -> list[str]:
    rows = db.execute(
        "SELECT fact FROM memories WHERE user_id = ? ORDER BY id", (user_id,)
    ).fetchall()
    return [r[0] for r in rows]


def add_fact(user_id: int, fact: str) -> None:
    fact = fact.strip()[:300]
    if not fact:
        return
    existing = {f.lower() for f in get_facts(user_id)}
    if fact.lower() in existing:
        return
    db.execute("INSERT INTO memories (user_id, fact) VALUES (?, ?)", (user_id, fact))
    # keep only the newest MAX_FACTS_PER_USER
    db.execute(
        """DELETE FROM memories WHERE user_id = ? AND id NOT IN (
               SELECT id FROM memories WHERE user_id = ? ORDER BY id DESC LIMIT ?)""",
        (user_id, user_id, MAX_FACTS_PER_USER),
    )
    db.commit()


def clear_facts(user_id: int) -> None:
    db.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
    db.commit()


# --------------------------------------------------------------------------
# Discord setup
# --------------------------------------------------------------------------
intents = discord.Intents.default()
intents.message_content = True


class Navya(discord.Client):
    def __init__(self):
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        await self.tree.sync()


bot = Navya()
history: dict[int, deque] = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))


def build_system_prompt(user: discord.abc.User) -> str:
    facts = get_facts(user.id)
    memory_block = (
        "\n\nTHINGS YOU REMEMBER ABOUT THIS PERSON:\n" + "\n".join(f"- {f}" for f in facts)
        if facts
        else "\n\nYou don't remember anything about this person yet."
    )
    mood = random.choice(MOODS)
    return (
        f"{BASE_PERSONA}\nCURRENT MOOD (subtle, don't announce it): {mood}"
        f"\nYou are currently talking with: {user.display_name}.{memory_block}"
    )


def split_message(text: str, limit: int = 1900) -> list[str]:
    """Split long text into Discord-sized chunks, preferring line breaks."""
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks


def should_reply(message: discord.Message) -> bool:
    if message.author.bot:
        return False
    if isinstance(message.channel, discord.DMChannel):
        return True
    if FREE_CHANNEL_ID and message.channel.id == FREE_CHANNEL_ID:
        return True
    if bot.user in message.mentions:
        return True
    ref = message.reference
    if ref and isinstance(ref.resolved, discord.Message):
        return ref.resolved.author == bot.user
    return False



async def generate_reply(message: discord.Message, user_text: str) -> str:
    channel_history = history[message.channel.id]

    channel_history.append({
        "role": "user",
        "content": f"{message.author.display_name}: {user_text}"
    })

    msgs = list(channel_history)

    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)

    contents = [
        {
            "role": "user" if m["role"] == "user" else "model",
            "parts": [{"text": m["content"]}]
        }
        for m in msgs
    ]

    response = await client_ai.aio.models.generate_content(
        model=MODEL,
        contents=contents,
        config={
            "system_instruction": build_system_prompt(message.author),
            "max_output_tokens": 700,
            "temperature": 1.0
        }
    )

    raw = response.text or ""

    for fact in REMEMBER_RE.findall(raw):
        add_fact(message.author.id, fact)

    clean = REMEMBER_RE.sub("", raw).strip()

    channel_history.append({
        "role": "assistant",
        "content": clean
    })

    return clean or "Say that again? 😅"


# --------------------------------------------------------------------------
# Events & commands
# --------------------------------------------------------------------------
@bot.event
async def on_ready():
    print(f"💖 Navya is online as {bot.user} (model: {MODEL})")
    await bot.change_presence(activity=discord.Activity(
        type=discord.ActivityType.listening, name="your stories ✨"))


@bot.event
async def on_message(message: discord.Message):
    if not should_reply(message):
        return

    # Remove the @mention from the text
    text = message.content.replace(f"<@{bot.user.id}>", "").replace(f"<@!{bot.user.id}>", "").strip()
    if not text:
        text = "(they just pinged you without a message)"

    async with message.channel.typing():
        try:
            reply = await generate_reply(message, text)
        except Exception as e:  # network, rate limit, etc.
            print("Error:", e)
            reply = "Oops, my thoughts got tangled for a moment 🙈 try again in a bit?"

    chunks = split_message(reply)
    await message.reply(chunks[0], mention_author=False)
    for extra in chunks[1:]:
        await message.channel.send(extra)


@bot.tree.command(name="memory", description="See what Navya remembers about you 💭")
async def memory_cmd(interaction: discord.Interaction):
    facts = get_facts(interaction.user.id)
    if not facts:
        await interaction.response.send_message(
            "I don't remember anything about you yet! Let's chat more 😄", ephemeral=True)
        return
    listing = "\n".join(f"• {f}" for f in facts)
    await interaction.response.send_message(
        f"Here's what I remember about you 💭\n{listing}"[:1900], ephemeral=True)


@bot.tree.command(name="forget", description="Make Navya forget everything about you 🧹")
async def forget_cmd(interaction: discord.Interaction):
    clear_facts(interaction.user.id)
    await interaction.response.send_message(
        "Poof! ✨ Memory wiped. Nice to meet you... again! 😉", ephemeral=True)


if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)
