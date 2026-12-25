import ast
import asyncio
import hmac
import logging
import operator
import os
import re
import sys
from datetime import datetime
from typing import Any

try:
    from flask import Flask, jsonify, request
except ImportError:  # pragma: no cover - permite ejecutar --offline sin Flask
    Flask = None
    jsonify = None
    request = None

try:
    from google import genai
except ImportError:  # pragma: no cover - permite modo offline sin google-genai
    genai = None

try:
    from telegram import Update
    from telegram.ext import (
        ApplicationBuilder,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )
except ImportError:  # pragma: no cover - permite modo offline sin python-telegram-bot
    Update = None
    ApplicationBuilder = None
    CommandHandler = None
    ContextTypes = None
    MessageHandler = None
    filters = None

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
MATH_EXPR_RE = re.compile(r"^[\d\s+\-*/().%]+$")
HAS_OPERATOR_RE = re.compile(r"[+\-*/%]")

_SAFE_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ai_client_cache: tuple[str, Any] | None = None


def _get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _get_ai_client() -> Any:
    """Devuelve un cliente de Gemini en caché cuando hay clave y librería."""
    global _ai_client_cache
    api_key = _get_env("GEMINI_API_KEY")
    if not api_key or genai is None:
        return None
    if _ai_client_cache is not None and _ai_client_cache[0] == api_key:
        return _ai_client_cache[1]
    client = genai.Client(api_key=api_key)
    _ai_client_cache = (api_key, client)
    return client


def _eval_math_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("Booleanos no permitidos")
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINARY_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(left) > 1e6 or abs(right) > 100):
            raise ValueError("Exponente o base demasiado grande")
        return _SAFE_BINARY_OPS[type(node.op)](left, right)
    raise ValueError("Operación no permitida")


def _try_solve_math(texto: str) -> str | None:
    expr = texto.strip()
    if len(expr) > 100 or not MATH_EXPR_RE.match(expr) or not HAS_OPERATOR_RE.search(expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_math_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expr} = {result}"


def split_message(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Divide textos largos respetando el límite de Telegram."""
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", limit // 2, limit)
        if split_at == -1:
            split_at = remaining.rfind(" ", limit // 2, limit)
        if split_at == -1:
            split_at = limit
        chunk = remaining[:split_at].rstrip()
        chunks.append(chunk if chunk else remaining[:limit])
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _estado_texto() -> str:
    telegram_ok = bool(_get_env("TELEGRAM_TOKEN")) and Update is not None
    gemini_ok = bool(_get_env("GEMINI_API_KEY")) and genai is not None
    webhook_secret_ok = bool(_get_env("WEBHOOK_SECRET"))
    modo = "online (con respaldo offline)" if gemini_ok else "offline local"
    return (
        f"Estado de Fr4nk13:\n"
        f"- Modo de respuestas: {modo}\n"
        f"- Telegram configurado: {'sí' if telegram_ok else 'no'}\n"
        f"- Webhook protegido: {'sí' if webhook_secret_ok else 'no'}\n"
        f"- Gemini configurado: {'sí' if gemini_ok else 'no'}\n"
        f"- Modelo: {_get_env('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)}"
    )


def respuesta_local(mensaje: str, fallback_por_error: bool = False) -> str:
    """Genera respuestas útiles sin conexión ni APIs externas."""
    texto = mensaje.strip()
    if not texto:
        return "Escribe un mensaje o usa /ayuda para ver lo que puedo hacer sin conexión."

    lower = texto.lower()
    comando = lower.split()[0].split("@")[0]

    if comando == "/start":
        return (
            "¡Hola! Soy Fr4nk13.\n"
            "Funciono en la nube con Gemini y también tengo modo offline local.\n"
            "Usa /ayuda para ver los comandos disponibles."
        )
    if comando in {"/help", "/ayuda"}:
        return (
            "Comandos disponibles (funcionan incluso sin internet):\n"
            "- /start: saludo inicial\n"
            "- /ayuda o /help: muestra esta ayuda\n"
            "- /estado o /status: estado de configuración\n"
            "- Hora o fecha actual (ej. '¿qué hora es?' o '¿qué día es hoy?')\n"
            "- Operaciones matemáticas (ej. '2 + 2 * 5')"
        )
    if comando in {"/status", "/estado"}:
        return _estado_texto()

    if re.search(r"\b(hola|buenos d[ií]as|buenas|hey|hi)\b", lower):
        return "¡Hola! Estoy en modo local. Puedo decirte la hora, la fecha, resolver cálculos o mostrar /estado."

    if re.search(r"\bhora\b", lower):
        return f"Hora local del servidor: {datetime.now().strftime('%H:%M:%S')}"

    if re.search(r"\b(fecha|qu[eé] d[ií]a)\b", lower):
        return f"Fecha local del servidor: {datetime.now().strftime('%Y-%m-%d')}"

    calculo = _try_solve_math(texto)
    if calculo is not None:
        return calculo

    if re.search(r"\bgracias\b", lower):
        return "¡De nada! Aquí sigo disponible."

    if fallback_por_error:
        return (
            "No pude conectar con Gemini en este momento (sin conexión o error temporal). "
            "Sigo activo en modo offline: prueba /ayuda, /estado, la hora/fecha o un cálculo."
        )
    return (
        "Estoy funcionando en modo offline local porque Gemini no está configurado. "
        "Prueba /ayuda, /estado, pregúntame la hora/fecha o envía un cálculo."
    )


def generar_respuesta(mensaje: str) -> tuple[str, str]:
    """Devuelve (texto, modo) usando Gemini cuando está disponible o respaldo offline."""
    texto = (mensaje or "").strip()
    if not texto:
        return respuesta_local(texto), "offline"

    comando = texto.lower().split()[0].split("@")[0]
    if comando in {"/start", "/help", "/ayuda", "/status", "/estado"}:
        return respuesta_local(texto), "offline"

    ai_client = _get_ai_client()
    if ai_client is None:
        return respuesta_local(texto), "offline"

    modelo = _get_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    try:
        response = ai_client.models.generate_content(
            model=modelo,
            contents=texto,
        )
        reply = getattr(response, "text", None)
        if isinstance(reply, str) and reply.strip():
            return reply.strip(), "gemini"
        logger.warning("Gemini devolvió una respuesta vacía; usando modo offline.")
    except Exception as exc:
        logger.error("Error al conectar con Gemini (%s); usando modo offline.", exc)

    return respuesta_local(texto, fallback_por_error=True), "offline"


async def _responder_mensaje(update: Any, context: Any, texto: str) -> None:
    message = update.effective_message
    if message is None:
        return
    for parte in split_message(texto):
        await message.reply_text(parte)


async def cmd_start(update: Any, context: Any) -> None:
    await _responder_mensaje(update, context, respuesta_local("/start"))


async def cmd_help(update: Any, context: Any) -> None:
    await _responder_mensaje(update, context, respuesta_local("/ayuda"))


async def cmd_status(update: Any, context: Any) -> None:
    await _responder_mensaje(update, context, respuesta_local("/estado"))


async def responder_con_ia(update: Any, context: Any) -> None:
    message = update.effective_message
    if message is None or not message.text:
        return

    try:
        await message.chat.send_action("typing")
    except Exception as exc:
        logger.warning("No se pudo enviar acción 'typing': %s", exc)

    respuesta, _ = await asyncio.to_thread(generar_respuesta, message.text)
    await _responder_mensaje(update, context, respuesta)


def _build_telegram_app(token: str) -> Any:
    tg_app = ApplicationBuilder().token(token).build()
    tg_app.add_handler(CommandHandler("start", cmd_start))
    tg_app.add_handler(CommandHandler(["help", "ayuda"], cmd_help))
    tg_app.add_handler(CommandHandler(["status", "estado"], cmd_status))
    tg_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, responder_con_ia))
    return tg_app


async def _procesar_update(json_data: dict[str, Any], token: str) -> None:
    """Inicializa y cierra la app dentro del mismo event loop para compatibilidad serverless."""
    tg_app = _build_telegram_app(token)
    async with tg_app:
        update = Update.de_json(json_data, tg_app.bot)
        if update is None:
            raise ValueError("Update de Telegram inválido")
        await tg_app.process_update(update)


def create_app() -> Any:
    if Flask is None:
        raise RuntimeError("Flask no está instalado. Ejecuta `pip install -r requirements.txt`.")

    flask_app = Flask(__name__)

    @flask_app.route("/", methods=["GET"])
    def index():
        gemini_ok = bool(_get_env("GEMINI_API_KEY")) and genai is not None
        telegram_ok = bool(_get_env("TELEGRAM_TOKEN")) and Update is not None
        return (
            jsonify(
                {
                    "status": "ok",
                    "bot": "Fr4nk13",
                    "mode": "online" if gemini_ok else "offline",
                    "telegram_configured": telegram_ok,
                    "webhook_secret_configured": bool(_get_env("WEBHOOK_SECRET")),
                    "gemini_configured": gemini_ok,
                }
            ),
            200,
        )

    @flask_app.route("/chat", methods=["POST"])
    def chat_local():
        """Endpoint local que funciona incluso sin Telegram ni internet."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "JSON inválido"}), 400
        mensaje = payload.get("message")
        if not isinstance(mensaje, str) or not mensaje.strip():
            return jsonify({"error": "El campo 'message' es obligatorio"}), 400

        reply, mode = generar_respuesta(mensaje)
        return jsonify({"reply": reply, "mode": mode}), 200

    @flask_app.route("/webhook", methods=["POST"])
    def webhook():
        """Recibe actualizaciones de Telegram verificadas con X-Telegram-Bot-Api-Secret-Token."""
        if Update is None or ApplicationBuilder is None:
            return jsonify({"error": "python-telegram-bot no está instalado"}), 503

        token = _get_env("TELEGRAM_TOKEN")
        if not token:
            return jsonify({"error": "TELEGRAM_TOKEN no configurado"}), 503

        secret = _get_env("WEBHOOK_SECRET")
        if not secret:
            return jsonify({"error": "WEBHOOK_SECRET no configurado"}), 503

        header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not hmac.compare_digest(header_secret, secret):
            return jsonify({"error": "unauthorized"}), 403

        json_data = request.get_json(silent=True)
        if not isinstance(json_data, dict) or "update_id" not in json_data:
            return jsonify({"error": "Payload de Telegram inválido"}), 400

        try:
            asyncio.run(_procesar_update(json_data, token))
        except ValueError as exc:
            logger.warning("Update rechazado: %s", exc)
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.error("Error al procesar actualización de Telegram: %s", exc)
            return jsonify({"error": "Error procesando el webhook"}), 502

        return jsonify({"ok": True}), 200

    return flask_app


def run_offline_cli() -> None:
    """Chat interactivo en terminal sin necesitar internet ni tokens."""
    print("Fr4nk13 — modo CLI (escribe 'salir' para terminar, '/ayuda' para comandos)")
    while True:
        try:
            entrada = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            return
        if not entrada:
            continue
        if entrada.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego.")
            return
        respuesta, modo = generar_respuesta(entrada)
        print(f"Fr4nk13 [{modo}] > {respuesta}")


app = create_app() if Flask is not None else None


if __name__ == "__main__":
    if "--offline" in sys.argv:
        run_offline_cli()
    elif app is None:
        print(
            "Flask no está instalado; iniciando modo CLI offline.\n"
            "Instala dependencias con: pip install -r requirements.txt"
        )
        run_offline_cli()
    else:
        host = _get_env("HOST", "127.0.0.1")
        port = int(_get_env("PORT", "5000"))
        debug = _get_env("DEBUG") == "1"
        app.run(host=host, port=port, debug=debug)
