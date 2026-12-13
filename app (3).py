"""AURA - Your Personal AI Companion (Phase 1)

Plain Flask backend: user profiles (students/adults/elderly), tasks &
reminders, settings. All data lives in local JSON files under data/.
No AI features in this phase.
"""

import os
import re
import time
from datetime import datetime

from dotenv import load_dotenv
from flask import Flask, Response, flash, jsonify, redirect, render_template, request, url_for

from services import ai_service, camera_service, face_service, voice_service
from services.json_database import JsonDatabase, JsonSettings
from services.crowpanel_bridge import crowpanel

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

app = Flask(__name__)
app.secret_key = "aura-phase1-dev-secret"
app.register_blueprint(crowpanel)   # CrowPanel screen + touch

db = {
    "student": JsonDatabase(os.path.join(DATA_DIR, "students.json")),
    "adult": JsonDatabase(os.path.join(DATA_DIR, "adults.json")),
    "elderly": JsonDatabase(os.path.join(DATA_DIR, "elderly.json")),
}
tasks_db = JsonDatabase(os.path.join(DATA_DIR, "tasks.json"))
settings_db = JsonSettings(
    os.path.join(DATA_DIR, "settings.json"),
    defaults={"owner_name": "Owner", "time_format": "24h", "theme": "dark"},
)

USER_TYPE_LABELS = {"student": "Student", "adult": "Adult", "elderly": "Elderly"}
PAGE_ENDPOINT = {"student": "students_page", "adult": "adults_page", "elderly": "elderly_page"}
WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------- helpers ----------

def now():
    return datetime.now()


def today_str():
    return now().strftime("%Y-%m-%d")


def validate_age(value):
    try:
        age = int(value)
    except (TypeError, ValueError):
        return None
    return age if 1 <= age <= 120 else None


def validate_phone(value):
    digits = re.sub(r"\D", "", value or "")
    return 7 <= len(digits) <= 15


def clean_for_speech(text):
    """Strip list dashes / extra whitespace so the ESP32 voice reads naturally."""
    text = re.sub(r"^\s*[-*]\s+", "", text or "", flags=re.M)
    text = re.sub(r"\s*\n+\s*", ". ", text)
    return re.sub(r"\s+", " ", text).strip()


def speak(text):
    """Say `text` on the ESP32 speaker (in a background thread, never raises).
    Turn off with the environment variable AURA_SPEAK_ON_ESP32=0."""
    if os.environ.get("AURA_SPEAK_ON_ESP32", "1") == "0":
        return
    text = clean_for_speech(text)
    if text:
        voice_service.speak_on_esp32_async(text)


def speak_json(payload):
    """jsonify(payload) and also speak its "reply" on the ESP32."""
    speak(payload.get("reply"))
    return jsonify(payload)


# Browser speech is muted so replies come out of the ESP32 speaker only.
_MUTE_BROWSER_VOICE = (
    "<script>try{window.SpeechSynthesis&&(SpeechSynthesis.prototype.speak=function(){});"
    "}catch(e){}</script>"
)


@app.after_request
def mute_browser_voice(response):
    """Inject a tiny script into every HTML page that disables the browser's
    own text-to-speech (the laptop speaker). Skipped when AURA_SPEAK_ON_ESP32=0."""
    if (
        os.environ.get("AURA_SPEAK_ON_ESP32", "1") != "0"
        and not response.direct_passthrough
        and (response.content_type or "").startswith("text/html")
    ):
        html = response.get_data(as_text=True)
        if "<head>" in html:
            response.set_data(html.replace("<head>", "<head>" + _MUTE_BROWSER_VOICE, 1))
    return response


def split_csv(value):
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def find_user(user_type, user_id):
    if user_type not in db or not user_id:
        return None
    return db[user_type].get(user_id)


def user_display_name(user_type, user_id):
    user = find_user(user_type, user_id)
    return user["name"] if user else "Unknown"


def log_activity(user_type, user_id, event):
    user = find_user(user_type, user_id)
    if not user:
        return
    activity = user.get("activity", [])
    activity.insert(0, {"event": event, "timestamp": now().strftime("%Y-%m-%d %H:%M")})
    db[user_type].update(user_id, {"activity": activity})


def task_datetime(task):
    try:
        return datetime.strptime("{} {}".format(task["date"], task["time"]), "%Y-%m-%d %H:%M")
    except (KeyError, ValueError):
        return None


def is_recurring(task):
    return bool(task.get("repeat_days"))


def recurring_due_today(task):
    return now().weekday() in (task.get("repeat_days") or [])


def recurring_done_today(task):
    return today_str() in (task.get("completed_dates") or [])


def task_is_pending_now(task):
    """True if this task still needs doing right now - for a recurring
    reminder that's "due today and not done today", for a one-off task
    that's simply "not completed"."""
    if is_recurring(task):
        return recurring_due_today(task) and not recurring_done_today(task)
    return not task.get("completed")


def repeat_label(task):
    days = sorted(task.get("repeat_days") or [])
    if not days:
        return ""
    if days == list(range(7)):
        return "Daily"
    return ", ".join(WEEKDAY_LABELS[d] for d in days)


def task_when_label(task):
    if is_recurring(task):
        return "{} at {}".format(repeat_label(task), task.get("time") or "no time set")
    when = " ".join(part for part in (task.get("date"), task.get("time")) if part)
    return when or "no date/time set"


def attach_recurring_flags(task):
    t = dict(task)
    t["is_recurring"] = is_recurring(t)
    t["due_today"] = recurring_due_today(t)
    t["done_today"] = recurring_done_today(t)
    t["repeat_label"] = repeat_label(t)
    return t


def all_users_grouped():
    return {
        "student": db["student"].all(),
        "adult": db["adult"].all(),
        "elderly": db["elderly"].all(),
    }


def attach_user_name(task):
    t = attach_recurring_flags(task)
    t["user_name"] = user_display_name(t.get("user_type"), t.get("user_id"))
    return t


def attach_linked_name(face):
    f = dict(face)
    f["linked_name"] = (
        user_display_name(face["user_type"], face["user_id"])
        if face.get("user_type") and face.get("user_id")
        else None
    )
    return f


def mention_users_payload():
    """Trimmed {type: [{id, name}]} for the @mention autocomplete script tag -
    avoids embedding full profile records (phone numbers, etc.) in page source."""
    return {
        user_type: [{"id": u["id"], "name": u["name"]} for u in users]
        for user_type, users in all_users_grouped().items()
    }


@app.context_processor
def inject_globals():
    return {
        "settings": settings_db.get_all(),
        "chat_users": all_users_grouped(),
        "mention_users": mention_users_payload(),
    }


# ---------- dashboard ----------

def get_today_and_upcoming(upcoming_limit=5):
    """(todays_tasks, upcoming_reminders) - shared by the dashboard and
    Aura's "what's on my schedule" chat query. todays_tasks mixes one-off
    tasks dated today with recurring reminders due today, like a phone
    clock's "today" alarm list."""
    all_tasks = tasks_db.all()
    today = today_str()
    todays_tasks = sorted(
        [
            attach_user_name(t) for t in all_tasks
            if (not is_recurring(t) and t.get("date") == today and not t.get("completed"))
            or (is_recurring(t) and task_is_pending_now(t))
        ],
        key=lambda t: t.get("time", ""),
    )

    current = now()
    upcoming = []
    for t in all_tasks:
        if is_recurring(t) or t.get("completed"):
            continue
        dt = task_datetime(t)
        if dt and dt >= current:
            upcoming.append((dt, t))
    upcoming.sort(key=lambda pair: pair[0])
    upcoming_reminders = [attach_user_name(t) for _, t in upcoming[:upcoming_limit]]

    return todays_tasks, upcoming_reminders


@app.route("/")
def dashboard():
    users = all_users_grouped()
    counts = {
        "students": len(users["student"]),
        "adults": len(users["adult"]),
        "elderly": len(users["elderly"]),
    }
    counts["total"] = counts["students"] + counts["adults"] + counts["elderly"]

    todays_tasks, upcoming_reminders = get_today_and_upcoming()

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        counts=counts,
        todays_tasks=todays_tasks,
        upcoming_reminders=upcoming_reminders,
    )


# ---------- user sections ----------

def build_user_record(user_type, form):
    name = (form.get("name") or "").strip()
    age = validate_age(form.get("age"))
    errors = []
    if not name:
        errors.append("Name is required.")
    if age is None:
        errors.append("Age must be a number between 1 and 120.")

    record = {"name": name, "age": age}

    if user_type == "student":
        klass = (form.get("class") or "").strip()
        school = (form.get("school") or "").strip()
        if not klass:
            errors.append("Class is required.")
        if not school:
            errors.append("School name is required.")
        record["class"] = klass
        record["school"] = school
        record["subjects"] = split_csv(form.get("subjects"))

    elif user_type == "adult":
        occupation = (form.get("occupation") or "").strip()
        if not occupation:
            errors.append("Occupation is required.")
        record["occupation"] = occupation
        record["interests"] = split_csv(form.get("interests"))

    elif user_type == "elderly":
        emergency_name = (form.get("emergency_name") or "").strip()
        emergency_phone = (form.get("emergency_phone") or "").strip()
        if not emergency_name:
            errors.append("Emergency contact name is required.")
        if not validate_phone(emergency_phone):
            errors.append("Emergency phone number must be 7-15 digits.")
        record["emergency_name"] = emergency_name
        record["emergency_phone"] = emergency_phone

    return record, errors


@app.route("/students")
def students_page():
    return render_template("students.html", active_page="students", users=db["student"].all())


@app.route("/adults")
def adults_page():
    return render_template("adults.html", active_page="adults", users=db["adult"].all())


@app.route("/elderly")
def elderly_page():
    return render_template("elderly.html", active_page="elderly", users=db["elderly"].all())


@app.route("/users/<user_type>/add", methods=["POST"])
def add_user(user_type):
    if user_type not in db:
        flash("Unknown user type.", "error")
        return redirect(url_for("dashboard"))

    record, errors = build_user_record(user_type, request.form)
    if errors:
        for err in errors:
            flash(err, "error")
        return redirect(url_for(PAGE_ENDPOINT[user_type]))

    record["activity"] = []
    created = db[user_type].add(record)
    log_activity(user_type, created["id"], "Profile created")
    flash("{} '{}' added successfully.".format(USER_TYPE_LABELS[user_type], created["name"]), "success")
    return redirect(url_for(PAGE_ENDPOINT[user_type]))


@app.route("/users/<user_type>/edit/<user_id>", methods=["POST"])
def edit_user(user_type, user_id):
    if user_type not in db or not find_user(user_type, user_id):
        flash("User not found.", "error")
        return redirect(url_for("dashboard"))

    record, errors = build_user_record(user_type, request.form)
    if errors:
        for err in errors:
            flash(err, "error")
        return redirect(url_for(PAGE_ENDPOINT[user_type]))

    db[user_type].update(user_id, record)
    log_activity(user_type, user_id, "Profile updated")
    flash("{} '{}' updated successfully.".format(USER_TYPE_LABELS[user_type], record["name"]), "success")
    return redirect(url_for(PAGE_ENDPOINT[user_type]))


@app.route("/users/<user_type>/delete/<user_id>", methods=["POST"])
def delete_user(user_type, user_id):
    if user_type not in db:
        flash("Unknown user type.", "error")
        return redirect(url_for("dashboard"))

    user = find_user(user_type, user_id)
    if not user:
        flash("User not found.", "error")
        return redirect(url_for(PAGE_ENDPOINT[user_type]))

    db[user_type].delete(user_id)
    tasks_db.delete_where(lambda t: t.get("user_id") == user_id and t.get("user_type") == user_type)
    flash("{} '{}' and related tasks deleted.".format(USER_TYPE_LABELS[user_type], user["name"]), "success")
    return redirect(url_for(PAGE_ENDPOINT[user_type]))


@app.route("/profile/<user_type>/<user_id>")
def profile(user_type, user_id):
    user = find_user(user_type, user_id)
    if not user:
        flash("User not found.", "error")
        return redirect(url_for("dashboard"))

    user_tasks = [t for t in tasks_db.all() if t.get("user_id") == user_id and t.get("user_type") == user_type]
    one_off = [t for t in user_tasks if not is_recurring(t)]
    pending = sorted(
        [t for t in one_off if not t.get("completed")],
        key=lambda t: (t.get("date", ""), t.get("time", "")),
    )
    completed = sorted(
        [t for t in one_off if t.get("completed")],
        key=lambda t: (t.get("date", ""), t.get("time", "")),
        reverse=True,
    )
    daily_reminders = sorted(
        [attach_recurring_flags(t) for t in user_tasks if is_recurring(t)],
        key=lambda t: t.get("time", ""),
    )

    current = now()
    reminders = []
    for t in pending:
        dt = task_datetime(t)
        if dt and dt >= current:
            reminders.append((dt, t))
    reminders.sort(key=lambda pair: pair[0])
    reminders = [t for _, t in reminders]

    return render_template(
        "profile.html",
        active_page=PAGE_ENDPOINT[user_type].replace("_page", ""),
        user=user,
        user_type=user_type,
        type_label=USER_TYPE_LABELS[user_type],
        back_url=url_for(PAGE_ENDPOINT[user_type]),
        pending_tasks=pending,
        completed_tasks=completed,
        daily_reminders=daily_reminders,
        reminders=reminders,
        activity=user.get("activity", []),
    )


# ---------- tasks & reminders ----------

@app.route("/tasks")
def tasks_page():
    all_tasks = tasks_db.all()
    one_off = [t for t in all_tasks if not is_recurring(t)]
    pending = sorted(
        [attach_user_name(t) for t in one_off if not t.get("completed")],
        key=lambda t: (t.get("date", ""), t.get("time", "")),
    )
    completed = sorted(
        [attach_user_name(t) for t in one_off if t.get("completed")],
        key=lambda t: (t.get("date", ""), t.get("time", "")),
        reverse=True,
    )
    daily_reminders = sorted(
        [attach_user_name(t) for t in all_tasks if is_recurring(t)],
        key=lambda t: t.get("time", ""),
    )
    return render_template(
        "tasks.html",
        active_page="tasks",
        pending_tasks=pending,
        completed_tasks=completed,
        daily_reminders=daily_reminders,
        weekday_labels=WEEKDAY_LABELS,
        users=all_users_grouped(),
    )


def extract_repeat_days(data):
    """repeat_days comes from checkboxes - request.form (has .getlist) for
    the manual form, or a plain list in the chat-confirm JSON payload."""
    if hasattr(data, "getlist"):
        raw = data.getlist("repeat_days")
    else:
        raw = data.get("repeat_days") or []
    days = set()
    for value in raw:
        try:
            day = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= day <= 6:
            days.add(day)
    return sorted(days)


def create_task(data):
    """Shared by the manual Add Task modal and the AI chat confirm step.
    `data` just needs a `.get(key)` method (works for request.form or a dict).
    A task is either one-off (needs date+time) or a recurring reminder
    (repeat_days + time, no date needed) - like a phone clock alarm."""
    title = (data.get("title") or "").strip()
    description = (data.get("description") or "").strip()
    user_choice = data.get("user_choice") or ""
    user_type, _, user_id = user_choice.partition(":")
    date = (data.get("date") or "").strip()
    time_ = (data.get("time") or "").strip()
    repeat_days = extract_repeat_days(data)

    errors = []
    if not title:
        errors.append("Task title is required.")
    if not find_user(user_type, user_id):
        errors.append("A valid associated user is required.")
    if not time_:
        errors.append("Time is required.")
    if repeat_days:
        date = ""
    else:
        if not date:
            errors.append("Date is required.")
        if date and time_:
            try:
                datetime.strptime("{} {}".format(date, time_), "%Y-%m-%d %H:%M")
            except ValueError:
                errors.append("Invalid date or time.")

    if errors:
        return None, errors

    task = tasks_db.add({
        "title": title,
        "description": description,
        "user_type": user_type,
        "user_id": user_id,
        "date": date,
        "time": time_,
        "completed": False,
        "repeat_days": repeat_days,
        "completed_dates": [],
    })
    log_activity(user_type, user_id, "Task added: {}".format(title))
    return task, []


@app.route("/tasks/add", methods=["POST"])
def add_task():
    task, errors = create_task(request.form)
    if errors:
        for err in errors:
            flash(err, "error")
        return redirect(url_for("tasks_page"))

    flash("Task '{}' added successfully.".format(task["title"]), "success")
    return redirect(url_for("tasks_page"))


@app.route("/tasks/complete/<task_id>", methods=["POST"])
def toggle_task(task_id):
    task = tasks_db.get(task_id)
    if not task:
        flash("Task not found.", "error")
        return redirect(url_for("tasks_page"))

    if is_recurring(task):
        dates = list(task.get("completed_dates") or [])
        today = today_str()
        if today in dates:
            dates.remove(today)
            new_status = False
        else:
            dates.append(today)
            new_status = True
        tasks_db.update(task_id, {"completed_dates": dates})
    else:
        new_status = not task.get("completed", False)
        tasks_db.update(task_id, {"completed": new_status})

    if new_status:
        log_activity(task.get("user_type"), task.get("user_id"), "Task completed: {}".format(task.get("title")))
        flash("Task '{}' marked completed.".format(task["title"]), "success")
    else:
        log_activity(task.get("user_type"), task.get("user_id"), "Task reopened: {}".format(task.get("title")))
        flash("Task '{}' marked pending.".format(task["title"]), "success")
    return redirect(url_for("tasks_page"))


@app.route("/tasks/delete/<task_id>", methods=["POST"])
def delete_task(task_id):
    task = tasks_db.get(task_id)
    if not task:
        flash("Task not found.", "error")
        return redirect(url_for("tasks_page"))

    tasks_db.delete(task_id)
    flash("Task '{}' deleted.".format(task["title"]), "success")
    return redirect(url_for("tasks_page"))


# ---------- AI chat ----------

def match_users(person_name):
    """Case-insensitive substring match of person_name against every user's
    name. Returns a list of {"type", "id", "name"} candidates."""
    if not person_name:
        return []
    needle = person_name.strip().lower()
    if not needle:
        return []
    matches = []
    for user_type, users in all_users_grouped().items():
        for u in users:
            if needle in u["name"].lower() or u["name"].lower() in needle:
                matches.append({"type": user_type, "id": u["id"], "name": u["name"]})
    return matches


def extract_mentions(message):
    """Find every '@Name' mention in message that matches a known profile.
    Exact (case-insensitive) name match only - the assistant's @ autocomplete
    always inserts the full name, so this stays reliable without needing a
    fuzzy regex. Returns a de-duplicated list of {"type", "id", "name"}."""
    lowered = (message or "").lower()
    seen = set()
    mentions = []
    for user_type, users in all_users_grouped().items():
        for u in users:
            key = (user_type, u["id"])
            if key in seen:
                continue
            if "@" + u["name"].lower() in lowered:
                seen.add(key)
                mentions.append({"type": user_type, "id": u["id"], "name": u["name"]})
    return mentions


def format_person_schedule(mention):
    """Plain-text (no AI call) summary of one person's pending tasks,
    soonest first - deterministic, so it can't hallucinate task data."""
    user = find_user(mention["type"], mention["id"])
    if not user:
        return "{} - I couldn't find that profile anymore.".format(mention["name"])

    pending = [
        t for t in tasks_db.all()
        if t.get("user_type") == mention["type"] and t.get("user_id") == mention["id"]
        and task_is_pending_now(t)
    ]
    if not pending:
        return "{} has no upcoming tasks or reminders scheduled.".format(user["name"])

    pending.sort(key=lambda t: (t.get("date") or "9999-99-99", t.get("time") or "99:99"))
    lines = ["{}'s upcoming tasks:".format(user["name"])]
    for t in pending:
        lines.append("- {} ({})".format(t.get("title") or "Untitled", task_when_label(t)))
    return "\n".join(lines)


QUERY_PHRASES = (
    "my schedule", "my tasks", "my reminders", "today's tasks", "todays tasks",
    "today's schedule", "todays schedule", "what's on my schedule", "whats on my schedule",
    "what do i have today", "what's on today", "whats on today", "my to-do", "my todo",
    "pending tasks", "anything scheduled", "what's scheduled", "whats scheduled",
    "my previous task", "my previous tasks", "my upcoming task", "my upcoming tasks",
    "my pending task", "my pending tasks",
)


def is_schedule_query(message):
    """True for "what's on my schedule today"-style questions - checked
    before the task-creation intent so "remind"/"task" in a query doesn't
    get misread as a request to create a new one."""
    lowered = (message or "").lower()
    return any(phrase in lowered for phrase in QUERY_PHRASES)


def format_today_schedule():
    """Plain-text (no AI call) summary of today's tasks plus upcoming
    reminders across everyone - the same data as the dashboard."""
    todays_tasks, upcoming_reminders = get_today_and_upcoming()

    lines = []
    if todays_tasks:
        lines.append("Today's tasks:")
        for t in todays_tasks:
            lines.append("- {} ({}) - {}".format(
                t.get("title") or "Untitled", t.get("time") or "no time set", t.get("user_name"),
            ))
    else:
        lines.append("Nothing scheduled for today.")

    if upcoming_reminders:
        lines.append("")
        lines.append("Upcoming reminders:")
        for t in upcoming_reminders:
            lines.append("- {} ({}) - {}".format(
                t.get("title") or "Untitled", task_when_label(t), t.get("user_name"),
            ))

    return "\n".join(lines)


def resolve_active_person(active_user):
    """`active_user` is a "type:id" string the frontend sends when a face
    has been recognized on the Aura camera widget - lets "my tasks" /
    "schedule my task" resolve to that person without an explicit
    @mention. Returns a {"type", "id", "name"} dict, or None."""
    user_type, _, user_id = (active_user or "").partition(":")
    user = find_user(user_type, user_id)
    if not user:
        return None
    return {"type": user_type, "id": user_id, "name": user["name"]}


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    history = payload.get("history") or []
    active_person = resolve_active_person(payload.get("active_user"))

    if not message:
        return speak_json({"type": "message", "reply": "Say something and I'll take a look."})

    mentions = extract_mentions(message)
    if mentions:
        reply = "\n\n".join(format_person_schedule(m) for m in mentions)
        return speak_json({"type": "message", "reply": reply})

    if is_schedule_query(message):
        if active_person:
            return speak_json({"type": "message", "reply": format_person_schedule(active_person)})
        return speak_json({"type": "message", "reply": format_today_schedule()})

    try:
        if ai_service.detect_intent(message) == "schedule":
            details = ai_service.extract_task_details(message, today_str())
            if details:
                matches = match_users(details["person_name"])
                best_guess = ""
                if len(matches) == 1:
                    best_guess = "{}:{}".format(matches[0]["type"], matches[0]["id"])
                elif not matches and active_person:
                    best_guess = "{}:{}".format(active_person["type"], active_person["id"])
                return speak_json({
                    "type": "confirm",
                    "reply": "Here's what I'll schedule - check the details and confirm:",
                    "task": {
                        "title": details["title"],
                        "description": details["description"],
                        "date": details["date"],
                        "time": details["time"],
                        "user_choice": best_guess,
                    },
                    "user_matches": matches,
                })
        reply = ai_service.chat_reply(message, history)
        return speak_json({"type": "message", "reply": reply})
    except Exception:
        return speak_json({
            "type": "message",
            "reply": "Sorry, I couldn't reach the AI service. Check your AI_PROVIDER API key and network connection.",
        })


@app.route("/chat/confirm", methods=["POST"])
def chat_confirm():
    payload = request.get_json(silent=True) or {}
    task, errors = create_task(payload)
    if errors:
        return jsonify({"success": False, "errors": errors})
    reply = "Done! I've scheduled '{}'.".format(task["title"])
    speak(reply)
    return jsonify({"success": True, "reply": reply})


@app.route("/chat/voice", methods=["POST"])
def chat_voice():
    audio_file = request.files.get("audio")
    if not audio_file:
        return jsonify({"success": False, "error": "No audio received."})

    try:
        text = voice_service.transcribe_wav(audio_file.read())
    except Exception:
        return jsonify({
            "success": False,
            "error": "Voice transcription isn't available. Make sure openai-whisper is installed.",
        })

    if not text:
        return jsonify({"success": False, "error": "Didn't catch that - try again."})
    return jsonify({"success": True, "text": text})


@app.route("/assistant")
def assistant_page():
    return render_template("assistant.html", active_page="assistant")


# ---------- vision (simulation + face recognition) ----------

RECOGNIZE_COOLDOWN_SECONDS = 60
_recognize_last_greet = {}
_recognize_event_id = 0


@app.route("/vision")
def vision_page():
    return render_template(
        "vision.html",
        active_page="vision",
        faces=[attach_linked_name(f) for f in face_service.list_faces()],
        camera_mode=camera_service.manager.get_mode(),
    )


@app.route("/vision/status")
def vision_status():
    """Lets any page (Vision, or the compact widget on Aura) sync its UI
    to the camera's real current mode on load, instead of assuming
    "off" - the camera is a single shared resource, so a mode started
    from one page is visible from any other."""
    return jsonify({"mode": camera_service.manager.get_mode()})


@app.route("/vision/simulation/start", methods=["POST"])
def vision_simulation_start():
    ok, error = camera_service.manager.switch_mode(camera_service.MODE_SIMULATION)
    return jsonify({"success": ok, "error": error})


@app.route("/vision/simulation/stop", methods=["POST"])
def vision_simulation_stop():
    camera_service.manager.stop()
    return jsonify({"success": True})


@app.route("/vision/simulation/stream")
def vision_simulation_stream():
    return Response(
        camera_service.manager.mjpeg_generator(camera_service.MODE_SIMULATION),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/vision/faces/start", methods=["POST"])
def vision_faces_start():
    ok, error = camera_service.manager.switch_mode(camera_service.MODE_FACE_REGISTER)
    return jsonify({"success": ok, "error": error})


@app.route("/vision/faces/stop", methods=["POST"])
def vision_faces_stop():
    camera_service.manager.stop()
    return jsonify({"success": True})


@app.route("/vision/faces/stream")
def vision_faces_stream():
    return Response(
        camera_service.manager.mjpeg_generator(camera_service.MODE_FACE_REGISTER),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/vision/faces/capture", methods=["POST"])
def vision_faces_capture():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    user_choice = payload.get("user_choice") or ""
    user_type, _, user_id = user_choice.partition(":")

    if not name:
        return jsonify({"success": False, "error": "Name is required."})
    if camera_service.manager.get_mode() != camera_service.MODE_FACE_REGISTER:
        return jsonify({"success": False, "error": "Start the camera first."})

    samples = []
    for _ in range(face_service.MAX_CAPTURE_SAMPLES):
        frame = camera_service.manager.get_raw_frame()
        if frame is not None:
            _, crop = face_service.detect_face(frame)
            if crop is not None:
                samples.append(crop)
        if len(samples) >= face_service.MAX_CAPTURE_SAMPLES:
            break
        time.sleep(0.2)

    record, error = face_service.register(name, user_type, user_id, samples)
    if error:
        return jsonify({"success": False, "error": error})
    return jsonify({"success": True, "face": {"id": record["id"], "name": record["name"]}})


@app.route("/vision/faces/delete/<face_id>", methods=["POST"])
def vision_faces_delete(face_id):
    face_service.delete(face_id)
    flash("Face removed.", "success")
    return redirect(url_for("vision_page"))


@app.route("/vision/recognize/start", methods=["POST"])
def vision_recognize_start():
    ok, error = camera_service.manager.switch_mode(camera_service.MODE_FACE_WATCH)
    return jsonify({"success": ok, "error": error})


@app.route("/vision/recognize/stop", methods=["POST"])
def vision_recognize_stop():
    camera_service.manager.stop()
    return jsonify({"success": True})


@app.route("/vision/recognize/stream")
def vision_recognize_stream():
    return Response(
        camera_service.manager.mjpeg_generator(camera_service.MODE_FACE_WATCH),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/vision/recognize/status")
def vision_recognize_status():
    global _recognize_event_id

    if camera_service.manager.get_mode() != camera_service.MODE_FACE_WATCH:
        return jsonify({"active": False, "event": None})

    result = camera_service.manager.get_watch_result()
    if not result:
        return jsonify({"active": True, "event": None})

    face = result["face"]
    face_id = face["id"]
    now_ts = time.time()
    if now_ts - _recognize_last_greet.get(face_id, 0) < RECOGNIZE_COOLDOWN_SECONDS:
        return jsonify({"active": True, "event": None})

    _recognize_last_greet[face_id] = now_ts
    _recognize_event_id += 1

    schedule_text = None
    if face.get("user_type") and face.get("user_id") and find_user(face["user_type"], face["user_id"]):
        schedule_text = format_person_schedule(
            {"type": face["user_type"], "id": face["user_id"], "name": face["name"]}
        )

    speak("Hey, hi {}! {}".format(face["name"], schedule_text or ""))

    return jsonify({
        "active": True,
        "event": {
            "event_id": _recognize_event_id,
            "name": face["name"],
            "user_type": face.get("user_type") or None,
            "user_id": face.get("user_id") or None,
            "greeting": "Hey, hi {}!".format(face["name"]),
            "schedule_text": schedule_text,
        },
    })


# ---------- settings ----------

@app.route("/settings")
def settings_page():
    return render_template("settings.html", active_page="settings")


@app.route("/settings/save", methods=["POST"])
def save_settings():
    owner_name = (request.form.get("owner_name") or "").strip()
    time_format = request.form.get("time_format")
    theme = request.form.get("theme")

    errors = []
    if not owner_name:
        errors.append("Owner name is required.")
    if time_format not in ("12h", "24h"):
        errors.append("Invalid time format.")
    if theme not in ("dark", "light"):
        errors.append("Invalid theme.")

    if errors:
        for err in errors:
            flash(err, "error")
        return redirect(url_for("settings_page"))

    settings_db.update({"owner_name": owner_name, "time_format": time_format, "theme": theme})
    flash("Settings saved successfully.", "success")
    return redirect(url_for("settings_page"))


@app.route("/settings/theme", methods=["POST"])
def set_theme():
    payload = request.get_json(silent=True) or {}
    theme = payload.get("theme")
    if theme not in ("dark", "light"):
        return jsonify({"success": False}), 400
    settings_db.update({"theme": theme})
    return jsonify({"success": True})


@app.route("/settings/clear-completed", methods=["POST"])
def clear_completed():
    removed = tasks_db.delete_where(lambda t: t.get("completed"))
    flash("Cleared {} completed task(s).".format(removed), "success")
    return redirect(url_for("settings_page"))


if __name__ == "__main__":
    # threaded=True: the /vision/*/stream MJPEG endpoints hold a connection
    # open, which would otherwise stall every other request (status polls,
    # page loads) behind the dev server's single worker thread.
    app.run(host="0.0.0.0", debug=True, threaded=True)   # 0.0.0.0 so the CrowPanel can reach it
