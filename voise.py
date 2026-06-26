import os
import tempfile
import telebot
from telebot.types import InlineKeyboardMarkup, InlineKeyboardButton
from faster_whisper import WhisperModel

BOT_TOKEN = "8850896871:AAFc6_VsbBOkjHu_0ewO21mafKxl1_Skqas"
bot = telebot.TeleBot(
    BOT_TOKEN,
    threaded=True,
    num_threads=8
)

english_next_message = set()

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8",
    cpu_threads=os.cpu_count(),
    num_workers=2
)


@bot.message_handler(commands=["start"])
def start(message):
    keyboard = InlineKeyboardMarkup()

    keyboard.add(
        InlineKeyboardButton(
            "English 🇺🇸",
            callback_data="english_once"
        )
    )

    bot.send_message(
        message.chat.id,
        "اهلين وسهلين \n\n"
        "اللغة العربية هي اللغة الافتراضية 🇸🇦\n\n"
        "إذا كان الصوت أو الفيديو باللغة الإنجليزية، اضغط الزر.\n"
        "سيتم استخدام الإنجليزية للرسالة القادمة فقط.",
        reply_markup=keyboard
    )


@bot.callback_query_handler(func=lambda call: call.data == "english_once")
def english_mode(call):
    english_next_message.add(call.from_user.id)

    bot.answer_callback_query(call.id, "English enabled.")

    bot.send_message(
        call.message.chat.id,
        "English mode enabled 🇺🇸\n\n"
        "Send your next voice/audio/video message."
    )


@bot.message_handler(content_types=["voice", "audio", "video"])
def transcribe_media(message):
    media_path = None

    try:
        if message.voice:
            file_id = message.voice.file_id
            suffix = ".ogg"

        elif message.audio:
            file_id = message.audio.file_id
            suffix = ".mp3"

        elif message.video:
            file_id = message.video.file_id
            suffix = ".mp4"

        else:
            return

        file_info = bot.get_file(file_id)
        data = bot.download_file(file_info.file_path)

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(data)
            media_path = temp.name

        user_id = message.from_user.id

        if user_id in english_next_message:
            english_next_message.remove(user_id)
            language = "en"
            beam_size = 2
            best_of = 2
        else:
            language = "ar"
            beam_size = 3
            best_of = 3

        segments, _ = model.transcribe(
            media_path,
            language=language,
            beam_size=beam_size,
            best_of=best_of,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            temperature=0
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        if text:
            bot.send_message(
                message.chat.id,
                text[:4000],
                reply_to_message_id=message.message_id
            )

    except Exception:
        pass

    finally:
        if media_path and os.path.exists(media_path):
            os.remove(media_path)


print("Bot is running...")

bot.infinity_polling(
    skip_pending=True,
    timeout=5,
    long_polling_timeout=5
)
