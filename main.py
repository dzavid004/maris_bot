import os
import asyncio
import logging
import time
from collections import defaultdict
from typing import Callable, Any

import httpx
from aiohttp import web
from aiogram import Bot, Dispatcher, F, BaseMiddleware
from aiogram.types import Message, TelegramObject
from aiogram.filters import CommandStart
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from dotenv import load_dotenv

# ─── Настройка логирования ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv(override=True)

# ─── Конфигурация ────────────────────────────────────────────────────────────
TOKEN              = os.getenv("TELEGRAM_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL          = os.getenv("LLM_MODEL", "google/gemini-2.5-flash-lite")
WEBHOOK_URL        = os.getenv("WEBHOOK_URL")
WEBHOOK_PATH       = os.getenv("WEBHOOK_PATH", "/webhook")
PORT               = int(os.getenv("PORT", "8000"))

if not TOKEN:
    raise RuntimeError("TELEGRAM_TOKEN не задан в .env")
if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY не задан в .env")
if not WEBHOOK_URL:
    raise RuntimeError("WEBHOOK_URL не задан в .env")

SYSTEM_PROMPT_PATH = "system_prompt.txt"
try:
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
        SYSTEM_PROMPT = f.read().strip()
except FileNotFoundError:
    raise RuntimeError(f"Файл {SYSTEM_PROMPT_PATH} не найден")

# Лимиты
MAX_INPUT_CHARS = 2000
MAX_HISTORY     = 10
RATE_LIMIT_SECS = 3
REQUEST_TIMEOUT = 15.0

DAILY_LIMIT     = 50       # максимум запросов от одного юзера в сутки
DAILY_LIMIT_TTL = 86400    # 24 часа в секундах

# ─── Глобальная httpx сессия (фикс #3: connection reuse) ─────────────────────
http_client: httpx.AsyncClient = None


async def get_http_client() -> httpx.AsyncClient:
    global http_client
    if http_client is None or http_client.is_closed:
        http_client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT)
    return http_client


# ─── История в памяти (массив) ───────────────────────────────────────────────
user_histories: dict[int, list[dict]] = {}

# Суточные счётчики: user_id -> {"count": int, "reset_at": float}
user_daily_counts: dict[int, dict] = {}

# Константы для различия успешного ответа от ошибки (фикс #1)
_ERROR_MARKER = "__ERROR__"


def get_history(user_id: int) -> list[dict]:
    if user_id not in user_histories:
        user_histories[user_id] = []
    return user_histories[user_id]


def add_to_history(user_id: int, role: str, content: str) -> None:
    history = get_history(user_id)
    history.append({"role": role, "content": content})
    if len(history) > MAX_HISTORY:
        user_histories[user_id] = history[-MAX_HISTORY:]


def check_daily_limit(user_id: int) -> bool:
    """Возвращает True если лимит НЕ превышен, False если превышен."""
    now = time.time()
    entry = user_daily_counts.get(user_id)

    if entry is None or now >= entry["reset_at"]:
        # Первый запрос или сутки истекли — сбрасываем счётчик
        user_daily_counts[user_id] = {"count": 1, "reset_at": now + DAILY_LIMIT_TTL}
        return True

    if entry["count"] >= DAILY_LIMIT:
        return False

    entry["count"] += 1
    return True


# ─── Rate Limiting Middleware (фикс #2: silent drop) ─────────────────────────
class RateLimitMiddleware(BaseMiddleware):
    def __init__(self, limit_seconds: float = RATE_LIMIT_SECS):
        self.limit   = limit_seconds
        self.last_ts: dict[int, float] = {}

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Any],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not isinstance(event, Message):
            return await handler(event, data)

        user = event.from_user
        if user is None:
            return

        user_id = user.id
        now     = time.monotonic()
        last    = self.last_ts.get(user_id, 0.0)

        if now - last < self.limit:
            # Silent drop — не отвечаем ничем, просто игнорируем
            return

        self.last_ts[user_id] = now
        return await handler(event, data)


# ─── Per-user Lock (Race Condition защита) ───────────────────────────────────
_user_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)


def get_user_lock(user_id: int) -> asyncio.Lock:
    return _user_locks[user_id]


# ─── Запрос к OpenRouter ──────────────────────────────────────────────────────
def _sanitize_input(text: str) -> str:
    return "".join(ch for ch in text if ch >= " " or ch in "\n\t").strip()


async def ask(question: str, history: list[dict]) -> str:
    """
    Возвращает ответ модели или строку с префиксом _ERROR_MARKER при ошибке.
    Префикс позволяет process_query не писать ошибку в историю (фикс #1).
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": question})

    try:
        client   = await get_http_client()
        response = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/my-tg-bot",
                "X-Title": "Maris Salon Bot",
            },
            json={
                "model": LLM_MODEL,
                "messages": messages,
                "max_tokens": 1000,
                "temperature": 0.0,
            },
        )
        response.raise_for_status()
        data = response.json()

        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            logger.warning("OpenRouter вернул пустой choices: %s", data)
            return _ERROR_MARKER + "Извините, получен пустой ответ от сервиса. Попробуйте ещё раз."

        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            logger.warning("OpenRouter: пустой content в choices[0]")
            return _ERROR_MARKER + "Извините, не удалось получить ответ. Попробуйте ещё раз."

        return content  # успешный ответ — без маркера

    except httpx.TimeoutException:
        logger.warning("Таймаут запроса к OpenRouter для модели %s", LLM_MODEL)
        return _ERROR_MARKER + "Извините, запрос занял слишком много времени. Попробуйте ещё раз."
    except httpx.HTTPStatusError as e:
        logger.error("HTTP-ошибка OpenRouter: %s — %s", e.response.status_code, e.response.text)
        return _ERROR_MARKER + "Извините, сервис временно недоступен. Попробуйте позже."
    except Exception as e:
        logger.exception("Неожиданная ошибка запроса к OpenRouter: %s", e)
        return _ERROR_MARKER + "Извините, произошла техническая ошибка. Попробуйте позже."


# ─── Обработка сообщения ─────────────────────────────────────────────────────
async def process_query(user_message: str, reply_target: Message, user_id: int) -> None:
    placeholder = None
    try:
        placeholder = await reply_target.answer("Секундочку...🔍")
    except Exception as e:
        logger.warning("Не удалось отправить placeholder: %s", e)
        return

    async with get_user_lock(user_id):
        if not check_daily_limit(user_id):
            try:
                await placeholder.edit_text(
                    "⚠️ Вы достигли лимита в 50 сообщений в сутки.\n"
                    "Лимит обновится через 24 часа — буду рада помочь снова! 🌸"
                )
            except Exception:
                pass
            return

        try:
            history       = get_history(user_id)
            response_text = await ask(user_message, history)

            is_error = response_text.startswith(_ERROR_MARKER)
            display_text = response_text[len(_ERROR_MARKER):] if is_error else response_text

            # Фикс #1: пишем в историю только успешные ответы
            if not is_error:
                add_to_history(user_id, "user",      user_message)
                add_to_history(user_id, "assistant", response_text)

            try:
                await placeholder.edit_text(display_text)
            except Exception as e:
                logger.warning("Не удалось отредактировать placeholder: %s", e)
                try:
                    await reply_target.answer(display_text)
                except Exception:
                    pass

        except Exception as e:
            logger.exception("Ошибка в process_query для user_id=%s: %s", user_id, e)
            try:
                await placeholder.edit_text("Произошла ошибка при обработке запроса.")
            except Exception:
                pass


# ─── Хэндлеры ────────────────────────────────────────────────────────────────
bot = Bot(token=TOKEN)
dp  = Dispatcher()

dp.message.middleware(RateLimitMiddleware())


@dp.message(CommandStart())
async def start(message: Message) -> None:
    user = message.from_user
    if user is None:
        return

    user_histories[user.id] = []
    first_name = user.first_name or "Гость"

    await message.answer(
        f"Здравствуйте, {first_name}! 🌸\n"
        "Вас приветствует салон красоты Maris — рады видеть вас!\n"
        "Чем могу помочь? Расскажите, что вас интересует — "
        "волосы, ногти, уход за лицом или что-то другое?"
    )


@dp.message(F.text)
async def chat(message: Message) -> None:
    user = message.from_user
    if user is None:
        return

    raw_text = message.text or ""

    if len(raw_text) > MAX_INPUT_CHARS:
        await message.answer(
            f"⚠️ Сообщение слишком длинное. Максимум — {MAX_INPUT_CHARS} символов."
        )
        return

    clean_text = _sanitize_input(raw_text)
    if not clean_text:
        await message.answer("⚠️ Сообщение не может быть пустым.")
        return

    await process_query(clean_text, message, user.id)


# ─── Запуск через вебхук ──────────────────────────────────────────────────────
async def on_startup(app: web.Application) -> None:
    global http_client
    http_client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT)
    webhook_full_url = WEBHOOK_URL.rstrip("/") + WEBHOOK_PATH
    await bot.set_webhook(webhook_full_url, drop_pending_updates=False)
    logger.info("✅ Вебхук установлен: %s", webhook_full_url)


async def on_shutdown(app: web.Application) -> None:
    global http_client
    if http_client and not http_client.is_closed:
        await http_client.aclose()
    logger.info("🛑 Бот остановлен")


def main() -> None:
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)

    SimpleRequestHandler(dispatcher=dp, bot=bot).register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)

    logger.info("🚀 Бот запущен через вебхук на порту %s", PORT)
    web.run_app(app, host="0.0.0.0", port=PORT)


if __name__ == "__main__":
    main()