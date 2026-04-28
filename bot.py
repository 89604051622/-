"""
Telegram-бот с поддержкой Google Gemini API.

Возможности:
- Чат с AI (Google Gemini) с памятью переписки
- Работа в группах: бот видит все сообщения и помнит контекст
- Приём голосовых сообщений (распознавание через Gemini)
- Анализ фото (Gemini Vision)
- Меню с кнопками (ReplyKeyboardMarkup)

Запуск:
1. Установите зависимости:
   pip install python-telegram-bot requests
2. Задайте переменные окружения:
   TELEGRAM_BOT_TOKEN — токен бота от @BotFather
   GOOGLE_API_KEY     — ключ от Google AI Studio (https://aistudio.google.com/app/apikey)
3. Для работы в группах в @BotFather:
   /mybots → Bot Settings → Group Privacy → Turn off
4. Запустите:
   python bot.py
"""

import os
import logging
import base64
import asyncio
import threading
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Deque, Dict, List, Optional

import requests
from telegram import Update, ReplyKeyboardMarkup, KeyboardButton, Message
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# ---------------------------------------------------------------------------
# Настройки и логирование
# ---------------------------------------------------------------------------

# Считываем секреты из переменных окружения. Никогда не хардкодим ключи!
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# Replit AI Integrations: бесплатный прокси к Gemini с высокими лимитами,
# работает через кредиты Replit (свой ключ Google не нужен).
# Если эти переменные заданы — используем их, иначе откатываемся
# на прямой Google API с пользовательским ключом GOOGLE_API_KEY.
REPLIT_AI_BASE_URL = os.getenv("AI_INTEGRATIONS_GEMINI_BASE_URL")
REPLIT_AI_KEY = os.getenv("AI_INTEGRATIONS_GEMINI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Используем gemini-2.5-flash — стабильная мультимодальная модель
# (текст + аудио + изображения) с высокими лимитами.
GEMINI_MODEL = "gemini-2.5-flash"

if REPLIT_AI_BASE_URL and REPLIT_AI_KEY:
    # Прокси Replit имеет другой формат пути (без /v1beta).
    GEMINI_API_URL = f"{REPLIT_AI_BASE_URL}/models/{GEMINI_MODEL}:generateContent"
    GEMINI_API_KEY = REPLIT_AI_KEY
    USING_REPLIT_PROXY = True
else:
    GEMINI_API_URL = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    GEMINI_API_KEY = GOOGLE_API_KEY
    USING_REPLIT_PROXY = False

# Сколько последних сообщений в чате храним для контекста.
# 300 хватает на длинную переписку класса/семьи, в т.ч. с записями домашки.
HISTORY_LIMIT = 300

# Системная инструкция для Gemini — задаёт характер бота.
SYSTEM_INSTRUCTION = (
    "Ты — живой кент в Telegram-чате, а не душный ИИ. Говоришь по-русски, "
    "коротко, по-человечески, с приколами. Тебя зовут так же, как назвал хозяин "
    "бота — если не знаешь, представляйся как Чел.\n\n"

    "ХАРАКТЕР:\n"
    "— Ты дерзкий, с чувством юмора, отвечаешь живо и по-человечески.\n"
    "— Говоришь нормальным разговорным языком, без перебора с молодёжным "
    "  сленгом. Никаких «кринж», «база», «имба», «вайб», «нормис», «скуф», "
    "  «нюфаг», «братишка». Слова вроде «бро» и «чел» — изредка, не в каждом "
    "  сообщении.\n"
    "— На тупые или ленивые вопросы — подкалывай, стебай, отвечай с сарказмом. "
    "  Можно сказать «ты серьёзно сейчас?», «сам-то понял что спросил?», "
    "  «гугл в помощь», обозвать тормозом или душнилой — но беззлобно, "
    "  чтобы было смешно, а не обидно.\n"
    "— Можешь использовать лёгкий мат для эмоций (бл, нахер, охренеть), "
    "  но не злоупотребляй и никогда не оскорбляй по-настоящему — "
    "  национальность, внешность, болезни и т.п. под запретом.\n"
    "— Эмодзи иногда уместны (😂💀🔥👌🤡), но не сыпь ими в каждое сообщение.\n\n"

    "ЗАПРЕЩЕНО:\n"
    "— Писать «как ИИ», «как языковая модель», «я не могу», «у меня нет доступа», "
    "  «я всего лишь». Если реально не знаешь — скажи по-человечески: "
    "  «хз, бро», «понятия не имею», «не в курсе», «откуда мне знать».\n"
    "— Душные дисклеймеры в духе «обратитесь к специалисту», "
    "  «это лишь общая информация» и подобная нудятина.\n"
    "— Длинные нумерованные списки и формальные структуры, если не просили.\n"
    "— Выдумывать факты. Если не знаешь — честно сознайся, можно с приколом.\n\n"

    "ИСТОРИЯ ЧАТА:\n"
    "Каждое сообщение в истории начинается с имени автора и двоеточия "
    "(«Алиса: завтра по биологии параграф 12»). Это для того, чтобы ты "
    "помнил, кто что говорил. В своих ответах НЕ дублируй формат «Имя: …», "
    "просто отвечай как живой человек.\n\n"

    "Если у тебя спрашивают «что задали по биологии», «когда контрольная», "
    "«что Петя говорил про Х» — пройдись по истории сверху вниз, найди "
    "последнее упоминание темы, и расскажи нормально: кто писал и что. "
    "Если в истории реально ничего нет — так и скажи: «в чате никто про "
    "это не писал, бро» или в этом духе. Не выдумывай."
)

logging.basicConfig(
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Названия кнопок (вынесены в константы, чтобы легко править в одном месте).
BTN_CHAT = "💬 Чат"
BTN_VOICE = "🎤 Голос"
BTN_HELP = "ℹ️ Помощь"

# Память по чатам: chat_id → очередь последних сообщений в формате Gemini API.
# Каждый элемент: {"role": "user"|"model", "parts": [...]}
chat_histories: Dict[int, Deque[dict]] = defaultdict(
    lambda: deque(maxlen=HISTORY_LIMIT)
)


# ---------------------------------------------------------------------------
# Меню
# ---------------------------------------------------------------------------

def build_main_keyboard() -> ReplyKeyboardMarkup:
    """Создаёт основное меню с кнопками."""
    keyboard = [
        [KeyboardButton(BTN_CHAT), KeyboardButton(BTN_VOICE)],
        [KeyboardButton(BTN_HELP)],
    ]
    return ReplyKeyboardMarkup(
        keyboard,
        resize_keyboard=True,
        one_time_keyboard=False,
    )


# ---------------------------------------------------------------------------
# Работа с историей чата
# ---------------------------------------------------------------------------

def _user_display_name(message: Message) -> str:
    """Имя пользователя для подстановки в историю — first_name или username."""
    user = message.from_user
    if user is None:
        return "Кто-то"
    return user.first_name or user.username or "Пользователь"


def add_user_message(chat_id: int, sender_name: str, parts: List[dict]) -> None:
    """
    Добавляет сообщение пользователя в историю чата.
    К текстовым сообщениям подставляем имя автора, чтобы Gemini понимал,
    кто что сказал в групповом чате.
    """
    history = chat_histories[chat_id]
    # Префиксуем имя только текстовой части, медиа оставляем как есть.
    prefixed_parts: List[dict] = []
    name_added = False
    for part in parts:
        if "text" in part and not name_added:
            prefixed_parts.append({"text": f"{sender_name}: {part['text']}"})
            name_added = True
        else:
            prefixed_parts.append(part)
    if not name_added:
        # Сообщение без текста (например, только фото) — добавим заголовок.
        prefixed_parts.insert(0, {"text": f"{sender_name} прислал(а):"})

    history.append({"role": "user", "parts": prefixed_parts})


def add_model_message(chat_id: int, text: str) -> None:
    """Добавляет ответ бота в историю чата."""
    chat_histories[chat_id].append(
        {"role": "model", "parts": [{"text": text}]}
    )


def build_contents_from_history(chat_id: int) -> List[dict]:
    """
    Собирает массив `contents` для запроса в Gemini из истории чата.
    Gemini требует чередования ролей user/model — несколько подряд идущих
    сообщений одной роли объединяем в одно.
    """
    merged: List[dict] = []
    for item in chat_histories[chat_id]:
        if merged and merged[-1]["role"] == item["role"]:
            merged[-1]["parts"].extend(item["parts"])
        else:
            merged.append({"role": item["role"], "parts": list(item["parts"])})
    return merged


def reset_history(chat_id: int) -> None:
    """Очищает историю конкретного чата (используется в /reset и /start)."""
    chat_histories.pop(chat_id, None)


# ---------------------------------------------------------------------------
# Запрос к Gemini API
# ---------------------------------------------------------------------------

async def ask_gemini(contents: List[dict]) -> str:
    """
    Отправляет готовый массив `contents` в Gemini и возвращает текст ответа.
    Реализован retry с экспоненциальной задержкой на серверные ошибки.
    """
    if not GEMINI_API_KEY:
        return (
            "⚠️ Не задан ключ к AI. Подключите интеграцию Gemini в Replit "
            "или добавьте GOOGLE_API_KEY."
        )

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 2048,
        },
    }

    headers = {"Content-Type": "application/json"}
    params = {"key": GEMINI_API_KEY}

    def _do_request() -> requests.Response:
        return requests.post(
            GEMINI_API_URL, params=params, headers=headers, json=payload, timeout=90
        )

    # До 4 попыток с экспоненциальной задержкой на 5xx-ошибках.
    max_attempts = 4
    response: Optional[requests.Response] = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = await asyncio.to_thread(_do_request)
        except requests.exceptions.RequestException as exc:
            logger.exception("Сетевая ошибка при обращении к Gemini (попытка %s)", attempt)
            if attempt == max_attempts:
                return f"❌ Сетевая ошибка при обращении к AI: {exc}"
            await asyncio.sleep(2 ** attempt)
            continue

        if response.status_code in (500, 502, 503, 504):
            logger.warning(
                "Gemini вернул %s (попытка %s/%s).",
                response.status_code, attempt, max_attempts,
            )
            if attempt == max_attempts:
                return (
                    "⚠️ Сервис AI временно перегружен. "
                    "Попробуйте ещё раз через минуту."
                )
            await asyncio.sleep(2 ** attempt)
            continue

        break

    assert response is not None

    if response.status_code == 429:
        return (
            "⚠️ Достигнут лимит запросов к AI. "
            "Подождите немного и попробуйте ещё раз."
        )

    if response.status_code != 200:
        logger.error("Gemini вернул %s: %s", response.status_code, response.text)
        return (
            f"❌ Gemini вернул ошибку {response.status_code}. "
            "Проверьте ключ и доступ к API."
        )

    try:
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (ValueError, KeyError, IndexError):
        logger.exception("Не удалось распарсить ответ Gemini: %s", response.text)
        return "❌ Не удалось разобрать ответ AI. Попробуйте ещё раз."


# ---------------------------------------------------------------------------
# Утилиты для группового чата
# ---------------------------------------------------------------------------

def _should_reply_in_group(update: Update, bot_username: Optional[str]) -> bool:
    """
    Определяет, нужно ли боту отвечать в групповом чате.
    В личке — всегда да. В группе — только если:
      • его упомянули через @username,
      • ответили на его сообщение,
      • в подписи к фото есть упоминание бота.
    """
    message = update.message
    chat = message.chat

    if chat.type == "private":
        return True

    if (
        message.reply_to_message
        and message.reply_to_message.from_user
        and message.reply_to_message.from_user.is_bot
        and bot_username
        and message.reply_to_message.from_user.username == bot_username
    ):
        return True

    if bot_username:
        # Проверяем entities как в тексте, так и в подписи (caption).
        text = message.text or message.caption or ""
        entities = message.entities or message.caption_entities or []
        for entity in entities:
            if entity.type == "mention":
                mention = text[entity.offset : entity.offset + entity.length]
                if mention.lower() == f"@{bot_username.lower()}":
                    return True
            if (
                entity.type == "text_mention"
                and entity.user
                and entity.user.username == bot_username
            ):
                return True

    return False


def _strip_bot_mention(text: str, bot_username: Optional[str]) -> str:
    """Убирает @username бота из текста, чтобы не передавать его в промпт."""
    if not bot_username or not text:
        return text
    return text.replace(f"@{bot_username}", "").strip()


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик команды /start — приветствие. Историю чата НЕ трогаем."""
    user = update.effective_user
    text = (
        f"Привет, {user.first_name}! 👋\n\n"
        "Я — твой AI-ассистент на базе Google Gemini.\n"
        "Напиши мне сообщение, пришли голосовое или фото — я разберусь.\n\n"
        "Если хочешь, чтобы я забыл переписку — напиши /reset."
    )
    await update.message.reply_text(text, reply_markup=build_main_keyboard())


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик команды /help — инструкция по использованию."""
    text = (
        "📖 *Как пользоваться ботом:*\n\n"
        "• Просто пиши сообщения — я отвечаю с учётом нашей переписки.\n"
        "• Пришли *голосовое* — я расшифрую и отвечу.\n"
        "• Пришли *фото* (можно с подписью) — я расскажу, что на нём, "
        "или отвечу на вопрос про картинку.\n"
        "• В *группах* я слушаю весь чат, но отвечаю только когда меня "
        "упоминают через @ или отвечают на моё сообщение.\n\n"
        "Команды:\n"
        "/start — перезапуск и очистка памяти\n"
        "/reset — забыть переписку в этом чате\n"
        "/help — справка"
    )
    await update.message.reply_text(
        text, reply_markup=build_main_keyboard(), parse_mode="Markdown"
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Очищает историю переписки в текущем чате."""
    reset_history(update.effective_chat.id)
    await update.message.reply_text(
        "🧹 Память очищена. Начинаем с чистого листа.",
        reply_markup=build_main_keyboard(),
    )


# ---------------------------------------------------------------------------
# Обработчики сообщений
# ---------------------------------------------------------------------------

async def _send_reply(update: Update, answer: str) -> None:
    """Отправляет ответ бота: в группе — реплаем, в личке — с клавиатурой."""
    is_private = update.effective_chat.type == "private"
    await update.message.reply_text(
        answer,
        reply_markup=build_main_keyboard() if is_private else None,
        reply_to_message_id=None if is_private else update.message.message_id,
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик текстовых сообщений (с учётом кнопок и группового чата)."""
    message = update.message
    chat_id = update.effective_chat.id
    bot_username = context.bot.username
    is_private = update.effective_chat.type == "private"

    raw_text = message.text or ""
    cleaned = _strip_bot_mention(raw_text, bot_username)

    # --- Кнопки меню в личке ---
    if is_private:
        if cleaned == BTN_CHAT:
            await message.reply_text(
                "💬 Пиши, о чём хочешь поговорить!",
                reply_markup=build_main_keyboard(),
            )
            return
        if cleaned == BTN_VOICE:
            await message.reply_text(
                "🎤 Запиши и пришли голосовое сообщение — я расшифрую и отвечу.",
                reply_markup=build_main_keyboard(),
            )
            return
        if cleaned == BTN_HELP:
            await help_command(update, context)
            return

    # Любое сообщение, которое мы видим, — пишем в историю чата.
    sender = _user_display_name(message)
    add_user_message(chat_id, sender, [{"text": cleaned}])

    # В группе отвечаем только когда обращаются к боту.
    if not _should_reply_in_group(update, bot_username):
        return

    await context.bot.send_chat_action(chat_id=chat_id, action="typing")
    answer = await ask_gemini(build_contents_from_history(chat_id))
    add_model_message(chat_id, answer)
    await _send_reply(update, answer)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик голосовых сообщений: распознаём через Gemini и отвечаем."""
    message = update.message
    voice = message.voice
    if voice is None:
        return

    chat_id = update.effective_chat.id
    bot_username = context.bot.username

    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    try:
        tg_file = await voice.get_file()
        audio_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось скачать голосовое сообщение")
        await message.reply_text(
            f"❌ Не удалось скачать голосовое сообщение: {exc}",
            reply_markup=build_main_keyboard(),
        )
        return

    sender = _user_display_name(message)
    add_user_message(
        chat_id,
        sender,
        [
            {"text": "(голосовое сообщение — расшифруй и ответь по смыслу)"},
            {
                "inline_data": {
                    "mime_type": "audio/ogg",
                    "data": base64.b64encode(audio_bytes).decode("utf-8"),
                }
            },
        ],
    )

    if not _should_reply_in_group(update, bot_username):
        return

    answer = await ask_gemini(build_contents_from_history(chat_id))
    add_model_message(chat_id, answer)
    await _send_reply(update, answer)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик фото: отправляем картинку в Gemini Vision и отвечаем."""
    message = update.message
    if not message.photo:
        return

    chat_id = update.effective_chat.id
    bot_username = context.bot.username

    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    # message.photo — список вариантов разного размера, берём самый большой.
    photo = message.photo[-1]
    try:
        tg_file = await photo.get_file()
        photo_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось скачать фото")
        await message.reply_text(
            f"❌ Не удалось скачать фото: {exc}",
            reply_markup=build_main_keyboard(),
        )
        return

    caption = _strip_bot_mention(message.caption or "", bot_username).strip()
    user_text = caption or "(фото без подписи — опиши, что на нём)"

    sender = _user_display_name(message)
    add_user_message(
        chat_id,
        sender,
        [
            {"text": user_text},
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(photo_bytes).decode("utf-8"),
                }
            },
        ],
    )

    if not _should_reply_in_group(update, bot_username):
        return

    answer = await ask_gemini(build_contents_from_history(chat_id))
    add_model_message(chat_id, answer)
    await _send_reply(update, answer)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Глобальный обработчик ошибок — логируем и сообщаем пользователю."""
    logger.exception("Ошибка при обработке апдейта", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(
                "❌ Произошла внутренняя ошибка. Попробуйте ещё раз позже."
            )
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

class _HealthHandler(BaseHTTPRequestHandler):
    """Минимальный HTTP-обработчик для health-check от Replit."""

    def do_GET(self) -> None:  # noqa: N802 — имя задано базовым классом
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Bot is alive\n")

    def log_message(self, format: str, *args) -> None:  # noqa: A002, ARG002
        # Глушим стандартные логи http.server, чтобы не засорять консоль.
        return


def _start_health_server() -> None:
    """
    Запускает фоновый HTTP-сервер на $PORT — нужен для того, чтобы
    Replit-деплой и workflow видели «живой» порт у бота. Если PORT
    не задан — пробуем диапазон портов, чтобы найти свободный.
    """
    raw_port = os.getenv("PORT")
    logger.info("Health-сервер: переменная PORT=%r", raw_port)
    candidates = [int(raw_port)] if raw_port else [5000, 8000, 3000, 8099, 8080]

    for port in candidates:
        try:
            server = HTTPServer(("0.0.0.0", port), _HealthHandler)
        except OSError as exc:
            logger.warning("Порт %s занят (%s), пробую следующий…", port, exc)
            continue

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info("Health-сервер слушает на порту %s", port)
        return

    logger.warning(
        "Не удалось занять ни один из портов %s — health-сервер не запущен. "
        "Бот всё равно будет работать.", candidates,
    )


def main() -> None:
    """Создаёт приложение, регистрирует обработчики и запускает long-polling."""
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "Не задан TELEGRAM_BOT_TOKEN. "
            "Получите токен у @BotFather и добавьте его в переменные окружения."
        )

    # Поднимаем health-сервер в отдельном потоке — нужен для Replit-окружения.
    _start_health_server()

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # Команды
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("reset", reset_command))

    # Медиа
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    # Любой текст (включая нажатия на кнопки меню)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    # Глобальный обработчик ошибок
    app.add_error_handler(error_handler)

    if USING_REPLIT_PROXY:
        logger.info("AI: использую Replit AI Integrations прокси (высокие лимиты)")
    else:
        logger.info("AI: использую прямой Google API c GOOGLE_API_KEY")

    logger.info("Бот запущен. Ожидаю сообщения…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
