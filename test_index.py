import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import index


class OfflineLogicTests(unittest.TestCase):
    def test_start_help_status_commands(self):
        for cmd in ("/start", "/start@Fr4nk13Bot", "/help", "/ayuda", "/status", "/estado"):
            reply, mode = index.generar_respuesta(cmd)
            self.assertEqual(mode, "offline")
            self.assertTrue(len(reply) > 0)

    def test_math_safe_evaluation(self):
        self.assertEqual(index.respuesta_local("2 + 2 * 5"), "2 + 2 * 5 = 12")
        self.assertEqual(index.respuesta_local("(10 - 2) / 4"), "(10 - 2) / 4 = 2")
        self.assertEqual(index.respuesta_local("1 / 0")[:6], "Estoy ")
        self.assertNotIn("=", index.respuesta_local("9 ** 999"))
        self.assertNotIn("=", index.respuesta_local("__import__('os').system('echo x')"))

    def test_word_boundary_matching(self):
        reply_historia = index.respuesta_local("cuéntame una historia")
        self.assertNotIn("¡Hola!", reply_historia)
        reply_ahora = index.respuesta_local("ahora mismo no")
        self.assertNotIn("Hora local", reply_ahora)
        self.assertIn("Hora local", index.respuesta_local("¿qué hora es?"))
        self.assertIn("Fecha local", index.respuesta_local("¿qué fecha es hoy?"))

    def test_split_message_respects_limit(self):
        long_text = ("linea de prueba\n" * 400).strip()
        parts = index.split_message(long_text, limit=100)
        self.assertTrue(len(parts) > 1)
        for part in parts:
            self.assertLessEqual(len(part), 100)
        self.assertEqual(index.split_message(""), [])
        self.assertEqual(index.split_message("corto", limit=100), ["corto"])

    def test_generar_respuesta_uses_gemini_when_available(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(text="Respuesta de prueba")
        with patch.object(index, "_get_ai_client", return_value=fake_client):
            reply, mode = index.generar_respuesta("Explica qué es Python")
        self.assertEqual((reply, mode), ("Respuesta de prueba", "gemini"))

    def test_generar_respuesta_falls_back_on_error_and_empty_text(self):
        failing_client = MagicMock()
        failing_client.models.generate_content.side_effect = ConnectionError("sin internet")
        with patch.object(index, "_get_ai_client", return_value=failing_client):
            reply, mode = index.generar_respuesta("cuéntame sobre el espacio")
        self.assertEqual(mode, "offline")
        self.assertIn("No pude conectar con Gemini", reply)

        empty_client = MagicMock()
        empty_client.models.generate_content.return_value = SimpleNamespace(text="   ")
        with patch.object(index, "_get_ai_client", return_value=empty_client):
            reply, mode = index.generar_respuesta("dime un dato")
        self.assertEqual(mode, "offline")
        self.assertIn("No pude conectar con Gemini", reply)


class TelegramHandlerTests(unittest.TestCase):
    def test_responder_con_ia_handles_none_and_typing_error(self):
        update_none = SimpleNamespace(effective_message=None)
        asyncio.run(index.responder_con_ia(update_none, None))

        msg = MagicMock()
        msg.text = "2 + 3"
        msg.chat.send_action = AsyncMock(side_effect=ConnectionError("offline"))
        msg.reply_text = AsyncMock()
        update = SimpleNamespace(effective_message=msg)
        asyncio.run(index.responder_con_ia(update, None))
        msg.reply_text.assert_awaited_once_with("2 + 3 = 5")


@unittest.skipIf(index.Flask is None, "Flask no instalado")
class FlaskRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = index.create_app()
        self.client = self.app.test_client()

    def test_health_and_local_chat(self):
        with patch.dict(os.environ, {}, clear=True):
            res = self.client.get("/")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.get_json()["mode"], "offline")

            bad = self.client.post("/chat", json={})
            self.assertEqual(bad.status_code, 400)

            ok = self.client.post("/chat", json={"message": "3 * 7"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.get_json(), {"reply": "3 * 7 = 21", "mode": "offline"})

    def test_webhook_security_and_validation(self):
        if index.Update is None:
            self.skipTest("python-telegram-bot no instalado")

        with patch.dict(os.environ, {}, clear=True):
            res = self.client.post("/webhook", json={"update_id": 1})
            self.assertEqual(res.status_code, 503)

        env = {"TELEGRAM_TOKEN": "123:ABC", "WEBHOOK_SECRET": "secreto"}
        with patch.dict(os.environ, env, clear=False):
            res = self.client.post("/webhook", json={"update_id": 1})
            self.assertEqual(res.status_code, 403)

            res = self.client.post(
                "/webhook",
                json={"invalid": True},
                headers={"X-Telegram-Bot-Api-Secret-Token": "secreto"},
            )
            self.assertEqual(res.status_code, 400)

            with patch.object(index, "_procesar_update", new=AsyncMock()) as mocked:
                res = self.client.post(
                    "/webhook",
                    json={"update_id": 42},
                    headers={"X-Telegram-Bot-Api-Secret-Token": "secreto"},
                )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.get_json(), {"ok": True})
            mocked.assert_awaited_once_with({"update_id": 42}, "123:ABC")


if __name__ == "__main__":
    unittest.main()
