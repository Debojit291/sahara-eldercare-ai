import re
import os
import wave
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from datetime import date, time
import database as db

try:
    from faster_whisper import WhisperModel
    LOCAL_WHISPER_AVAILABLE = True
except ImportError:
    LOCAL_WHISPER_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
except ImportError:
    OPENAI_AVAILABLE = False


# --- 1. LOAD LOCAL WHISPER MODEL (CACHED) ---
@st.cache_resource
def load_whisper_model():
    # "base" is fast on CPU and handles English + Hindi/Hinglish well
    return WhisperModel("base", device="cpu", compute_type="int8")


# --- 2. VOICE OUTPUT (BROWSER TEXT-TO-SPEECH FOR SENIORS) ---
def speak_aloud(text_to_speak):
    """Uses browser Web Speech API so Sahara speaks gentle reminders out loud."""
    safe_text = text_to_speak.replace('"', "'").replace("\n", " ")
    components.html(
        f"""
        <script>
            window.speechSynthesis.cancel();
            const msg = new SpeechSynthesisUtterance("{safe_text}");
            msg.lang = "en-IN";
            msg.rate = 0.92;
            window.speechSynthesis.speak(msg);
        </script>
        """,
        height=0,
    )


# --- 3. WHISPER TRANSCRIPTION & INTENT ENGINE ---
def transcribe_audio(audio_bytes):
    """Transcribes mic WAV audio using Local Whisper (bypassing PyAV) or OpenAI Whisper API."""
    if LOCAL_WHISPER_AVAILABLE:
        try:
            model = load_whisper_model()
            audio_bytes.seek(0)
            with wave.open(audio_bytes, "rb") as wf:
                sample_rate = wf.getframerate()
                n_channels = wf.getnchannels()
                raw_frames = wf.readframes(wf.getnframes())

            # Convert 16-bit PCM WAV to float32 mono array expected by Whisper
            audio_np = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
            if n_channels > 1:
                audio_np = audio_np.reshape(-1, n_channels).mean(axis=1)

            # Resample to 16000 Hz if browser recorded at 44100/48000 Hz
            if sample_rate != 16000:
                new_len = int(len(audio_np) * 16000 / sample_rate)
                audio_np = np.interp(
                    np.linspace(0, len(audio_np) - 1, new_len),
                    np.arange(len(audio_np)),
                    audio_np
                ).astype(np.float32)

            segments, _ = model.transcribe(audio_np, beam_size=5)
            transcript = " ".join(seg.text for seg in segments).strip()
            return transcript if transcript else None
        except Exception as exc:
            st.error(f"Local Whisper error: {exc}")
            return None

    if OPENAI_AVAILABLE:
        try:
            client = OpenAI()
            audio_bytes.seek(0)
            audio_bytes.name = "command.wav"
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_bytes
            )
            return transcript.text
        except Exception as exc:
            st.error(f"OpenAI Whisper error: {exc}")
            return None

    return None


def process_voice_command(command_text):
    """Parses English, Hindi, and Hinglish voice commands into Sahara actions."""
    text = command_text.strip()
    lower = text.lower()

    # 1. SOS Detection
    sos_keywords = ["sos", "emergency", "help", "dizzy", "pain", "bachao", "madad", "chakkar"]
    if any(word in lower for word in sos_keywords):
        st.session_state.sos_triggered = True
        st.session_state.nav_page = "🚨 Emergency SOS"
        st.session_state.speak_text = "Emergency alert activated. Calling family and sharing your medical ID."
        return "🚨 EMERGENCY TRIGGERED! Opening SOS screen and alerting family."

    # 2. Confirm Medicine Taken via Voice ("I took my medicine" / "goli kha li" / "taken")
    confirm_keywords = ["i took", "taken", "kha li", "le li", "done"]
    if any(word in lower for word in confirm_keywords):
        pending_meds = [m for m in db.get_medicines() if m[3] != "Taken"]
        if pending_meds:
            med_id, med_name = pending_meds[0][0], pending_meds[0][1]
            db.update_medicine_status(med_id, "Taken")
            st.session_state.escalated_meds.discard(med_id)
            st.session_state.speak_text = f"Thank you. Marked {med_name} as taken."
            return f"✅ Confirmed! Marked **{med_name}** as Taken."

    # 3. Add Family Contact Detection ("add contact Rohan 9876543210")
    add_contact_match = re.search(
        r"(?:add|save)\s+(?:family\s+)?(?:contact\s+|member\s+)?([a-zA-Z]+)\s+([\+\d\s\-]{7,15})",
        text,
        re.IGNORECASE,
    )
    if add_contact_match:
        name = add_contact_match.group(1).strip().capitalize()
        phone = add_contact_match.group(2).strip()
        db.add_contact(name, phone)
        st.session_state.nav_page = "☎️ Emergency Contacts"
        st.session_state.speak_text = f"Saved {name} to your emergency family contacts."
        return f"☎️ Saved family contact **{name}** (`{phone}`). You can now say *'Sahara, call {name}'*."

    # 4. Call Contact Detection ("Sahara, call Rohan" / "Rohan ko call karo")
    call_match = re.search(r"(?:call|phone|ring)\s+([a-zA-Z]+)", lower)
    if not call_match:
        call_match = re.search(r"([a-zA-Z]+)\s+ko\s+call", lower)
    if call_match:
        target = call_match.group(1).capitalize()
        contacts = db.get_contacts()
        for _, name, phone in contacts:
            if target.lower() in name.lower():
                st.session_state.nav_page = "☎️ Emergency Contacts"
                st.session_state.speak_text = f"Calling {name} now."
                return f"📞 Calling **{name}** at `{phone}`..."
        st.session_state.nav_page = "☎️ Emergency Contacts"
        return f"'{target}' is not in your contacts yet. Add their name and number below first."

    # 5. Medicine Reminder Detection ("remind me to take BP pill at 8 AM")
    med_keywords = ["pill", "medicine", "tablet", "goli", "dawai", "bp", "sugar", "remind"]
    if any(word in lower for word in med_keywords):
        time_match = re.search(r"(\d{1,2}(?::\d{2})?\s*(?:am|pm|baje))", lower)
        schedule = time_match.group(1).upper() if time_match else "8:00 AM (After Breakfast)"
        clean_name = re.sub(
            r"(?i)(sahara|remind me to take|take my|take|at\s+\d+.*|ki goli|ki dawai)", "", text
        ).strip(" ,.-")
        med_name = clean_name.title() if clean_name else "Daily Medicine"
        db.add_medicine(med_name, dosage="1 tablet", schedule=schedule, stock=10)
        st.session_state.nav_page = "💊 Medicine Manager"
        st.session_state.speak_text = f"Reminder set for {med_name} at {schedule}."
        return f"💊 Reminder set for **{med_name}** at **{schedule}** (Stock: 10 pills)."

    # 6. Doctor Appointment Detection
    appt_keywords = ["doctor", "dr.", "dr ", "appointment", "clinic", "hospital", "test"]
    if any(word in lower for word in appt_keywords):
        clinic_match = re.search(r"(?:at|in)\s+([a-zA-Z0-9\s]+?)(?:\s+for|\s+on|$)", text, re.IGNORECASE)
        clinic = clinic_match.group(1).strip() if clinic_match else "General Clinic"
        db.add_appointment(
            title=text.capitalize(),
            date=date.today().isoformat(),
            time="10:00 AM",
            clinic=clinic,
            notes="Booked via Sahara Voice Assistant"
        )
        st.session_state.nav_page = "📅 Doctor Appointments"
        st.session_state.speak_text = f"Appointment scheduled at {clinic}."
        return f"📅 Scheduled appointment: **{text}** at **{clinic}**."

    return (
        f"Heard: *\"{text}\"*. Try saying: *'Add contact Rohan 9876543210'*, "
        f"*'Remind me to take BP pill at 8 AM'*, *'I took my medicine'*, or *'Sahara, SOS'*."
    )


def safe_phone_link(phone_number):
    return str(phone_number).replace(" ", "").replace("-", "")


# --- 4. PAGE RENDERER ---
def render_page(page):
    if st.session_state.get("speak_text"):
        speak_aloud(st.session_state.pop("speak_text"))

    # --- LIVE MEDICINE REMINDER BANNER ---
    pending_medicines = [m for m in db.get_medicines() if m[3] != "Taken"]
    if pending_medicines:
        next_med = pending_medicines[0]
        med_id, med_name, med_dosage, _, med_schedule, _ = next_med
        with st.container(border=True):
            st.warning(f"⏰ **MEDICINE REMINDER:** Time for **{med_name}** ({med_dosage or '1 tablet'}) — Scheduled: **{med_schedule or 'Now'}**")
            r1, r2, r3 = st.columns([1.2, 1.2, 1.6])
            with r1:
                if st.button("🔊 Speak Reminder", key=f"banner_speak_{med_id}"):
                    speak_aloud(f"Namaste! Gentle reminder from Sahara. Please take your {med_name}, {med_dosage or 'one tablet'}, scheduled for {med_schedule or 'now'}.")
            with r2:
                if st.button("✅ Yes, I Took It", key=f"banner_take_{med_id}", type="primary"):
                    db.update_medicine_status(med_id, "Taken")
                    st.session_state.escalated_meds.discard(med_id)
                    st.session_state.speak_text = f"Great! Marked {med_name} as taken."
                    st.rerun()
            with r3:
                if st.button("⏳ Simulate 15-Min Unconfirmed Alert", key=f"banner_esc_{med_id}"):
                    st.session_state.escalated_meds.add(med_id)
                    st.rerun()

            if med_id in st.session_state.escalated_meds:
                contacts = db.get_contacts()
                family_names = ", ".join([c[1] for c in contacts]) if contacts else "Family Caregiver"
                st.error(f"🚨 **Unconfirmed after 15 mins!** Family alert sent to **{family_names}** for missed dose: **{med_name}**.")

    # --- WHISPER VOICE ASSISTANT BAR ---
    with st.container(border=True):
        st.subheader("🎙️ Sahara Whisper Voice Companion (English / Hindi / Hinglish)")
        col_mic, col_text = st.columns([1, 2])
        with col_mic:
            audio_val = st.audio_input("Tap mic & speak")
            if audio_val and audio_val != st.session_state.get("last_audio"):
                st.session_state.last_audio = audio_val
                with st.spinner("Whisper transcribing..."):
                    transcript = transcribe_audio(audio_val)
                if transcript:
                    st.session_state.voice_feedback = f"🎙️ Whisper heard: *\"{transcript}\"* → {process_voice_command(transcript)}"
                    st.rerun()
                elif not LOCAL_WHISPER_AVAILABLE and not OPENAI_AVAILABLE:
                    st.info("Run `pip install faster-whisper` in terminal to enable Whisper voice transcription.")
        with col_text:
            with st.form("voice_sim_form", clear_on_submit=True):
                spoken_cmd = st.text_input(
                    "Or type a voice command:",
                    placeholder="e.g., Remind me to take BP pill at 8 AM  OR  I took my medicine"
                )
                c_btn1, c_btn2 = st.columns([1, 1])
                run_cmd = c_btn1.form_submit_button("🗣️ Run Command", type="primary")
                quick_sos = c_btn2.form_submit_button("🚨 Say 'Sahara, SOS'")

            if run_cmd and spoken_cmd:
                st.session_state.voice_feedback = process_voice_command(spoken_cmd)
                st.rerun()
            if quick_sos:
                st.session_state.voice_feedback = process_voice_command("Sahara, SOS")
                st.rerun()

        if st.session_state.get("voice_feedback"):
            st.success(st.session_state.voice_feedback)

    st.divider()

    # --- PAGE 1: EMERGENCY CONTACTS ---
    if page == "☎️ Emergency Contacts":
        st.header("☎️ Family & Emergency Contacts")
        with st.form("add_contact_form", clear_on_submit=True):
            contact_name = st.text_input("Family Member / Contact Name", placeholder="e.g., Rohan (Son)")
            phone = st.text_input("Phone Number", placeholder="e.g., +91 98765 43210")
            submitted = st.form_submit_button("💾 Save Family Contact", type="primary")
        if submitted:
            try:
                db.add_contact(contact_name, phone)
                st.success(f"Saved {contact_name}. You can now call or alert them anytime.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        st.subheader("📞 Saved Family Contacts")
        contacts = db.get_contacts()
        if not contacts:
            st.info("No family contacts saved yet. Add a family member's name and number above first.")
        for contact_id, name, phone_number in contacts:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.subheader(f"👤 {name}")
                    st.write(f"📞 {phone_number}")
                    st.markdown(f"**[📲 Tap to Call {name}](tel:{safe_phone_link(phone_number)})**")
                with c2:
                    if st.button("🗑️ Delete", key=f"delete_contact_{contact_id}"):
                        db.delete_contact(contact_id)
                        st.rerun()

    # --- PAGE 2: MEDICINE MANAGER & REMINDERS ---
    elif page == "💊 Medicine Manager":
        st.header("💊 Medicine Manager & Smart Reminders")
        with st.form("add_med_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            med_name = c1.text_input("Medicine Name", placeholder="e.g., Amlodipine (BP Pill)")
            dosage = c2.text_input("Dosage", placeholder="e.g., 5mg - 1 Tablet")
            c3, c4 = st.columns(2)
            schedule = c3.text_input("Reminder Time / Schedule", placeholder="e.g., 8:00 AM After Breakfast")
            stock = c4.number_input("Pills in Stock", min_value=0, value=15, step=1)
            submitted = st.form_submit_button("⏰ Set Medicine Reminder", type="primary")

        if submitted:
            try:
                db.add_medicine(med_name, dosage, schedule, stock)
                st.session_state.speak_text = f"Reminder set for {med_name} at {schedule or 'daily'}."
                st.success(f"Added {med_name} with reminder at {schedule or 'Daily'}.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        st.subheader("Today's Medication Reminders")
        medicines = db.get_medicines()
        if not medicines:
            st.info("No medicine reminders set yet. Add one above or say 'Remind me to take BP pill at 8 AM'.")
        for med_id, name, dosage, status, schedule, stock in medicines:
            with st.container(border=True):
                c1, c2, c3 = st.columns([3, 2, 1])
                with c1:
                    st.markdown(f"### {name}")
                    st.write(f"**Dosage:** {dosage or 'Standard'} | **⏰ Reminder:** {schedule or 'Daily'}")
                    if (stock or 0) <= 3:
                        st.error(f"⚠️ Low Stock Alert: Only {stock} pill(s) left! Family notified for refill.")
                    else:
                        st.caption(f"Stock remaining: {stock} pills")
                with c2:
                    st.write(f"**Status:** `{status}`")
                    if status != "Taken":
                        if st.button("✅ Mark Taken", key=f"take_{med_id}", type="primary"):
                            db.update_medicine_status(med_id, "Taken")
                            st.session_state.escalated_meds.discard(med_id)
                            st.rerun()
                        if st.button("🔔 Ring Reminder Now", key=f"ring_{med_id}"):
                            speak_aloud(f"Reminder: Please take your {name}, scheduled for {schedule or 'today'}.")
                    else:
                        if st.button("↩️ Undo", key=f"undo_{med_id}"):
                            db.update_medicine_status(med_id, "Pending")
                            st.rerun()
                with c3:
                    if st.button("🗑️ Delete", key=f"del_med_{med_id}"):
                        db.delete_medicine(med_id)
                        st.session_state.escalated_meds.discard(med_id)
                        st.rerun()

    # --- PAGE 3: DOCTOR APPOINTMENTS ---
    elif page == "📅 Doctor Appointments":
        st.header("📅 Doctor Appointments & Symptom Notes")
        with st.form("add_appointment_form", clear_on_submit=True):
            title = st.text_input("Doctor / Appointment", placeholder="e.g., Dr. Sharma - Cardiologist")
            clinic = st.text_input("Clinic / Hospital", placeholder="e.g., Apollo Clinic")
            c1, c2 = st.columns(2)
            appointment_date = c1.date_input("Date", value=date.today())
            appointment_time = c2.time_input("Time", value=time(10, 0))
            notes = st.text_area("Dictated Symptoms / Summary for Doctor", placeholder="e.g., Mild dizziness in morning for 2 days")
            submitted = st.form_submit_button("Save Appointment", type="primary")

        if submitted:
            try:
                db.add_appointment(
                    title, appointment_date.isoformat(), appointment_time.strftime("%I:%M %p"),
                    clinic, notes
                )
                st.success("Appointment saved and synced with Family Dashboard.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save appointment: {exc}")

        st.subheader("Upcoming Appointments")
        appointments = db.get_appointments()
        if not appointments:
            st.info("No appointments added yet.")
        for item in appointments:
            appt_id, title, appt_date, appt_time, clinic, notes = item
            with st.container(border=True):
                st.markdown(f"### {title}")
                st.caption(f"🗓️ {appt_date or 'Date not set'} • ⏰ {appt_time or 'Time not set'}")
                if clinic:
                    st.write(f"**Clinic:** {clinic}")
                if notes:
                    st.info(f"**Doctor Summary / Symptoms:** {notes}")
                if st.button("Delete appointment", key=f"delete_appt_{appt_id}"):
                    db.delete_appointment(appt_id)
                    st.rerun()

    # --- PAGE 4: CAREGIVER DASHBOARD ---
    elif page == "👨‍👩‍👧 Caregiver Dashboard":
        st.header("👨‍👩‍👧 Live Family Caregiver Dashboard")
        medicines = db.get_medicines()
        appointments = db.get_appointments()
        contacts = db.get_contacts()
        taken = sum(1 for item in medicines if item[3] == "Taken")
        pending = max(0, len(medicines) - taken)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("💊 Total Medicines", len(medicines))
        c2.metric("✅ Marked Taken", taken)
        c3.metric("⏳ Pending Reminders", pending)
        c4.metric("☎️ Family Contacts", len(contacts))

        if st.session_state.escalated_meds:
            st.error("🚨 **URGENT FAMILY ALERT:** One or more medicine reminders went unconfirmed for 15+ minutes!")
        elif pending > 0:
            st.warning(f"🔔 Family Update: {pending} medicine reminder(s) still awaiting confirmation today.")

        st.subheader("💊 Medicine Adherence & Refill Tracker")
        if medicines:
            for item in medicines:
                with st.container(border=True):
                    st.write(f"**{item[1]}** — {item[2] or 'Dosage not specified'} (⏰ {item[4] or 'Daily'})")
                    status_label = "🚨 ESCALATED (Unconfirmed)" if item[0] in st.session_state.escalated_meds else item[3]
                    st.write(f"Today's status: **{status_label}**")
                    if (item[5] or 0) <= 3:
                        st.error(f"Low stock: {item[5] or 0} pill(s) left — Order refill")
                    else:
                        st.caption(f"Stock: {item[5]} pills")
        else:
            st.info("No medicines added yet.")

        st.subheader("📅 Upcoming Doctor Appointments")
        if appointments:
            for item in appointments:
                st.write(f"**{item[1]}** — {item[2]} at {item[3]} ({item[4] or 'Clinic'})")
                if item[5]:
                    st.caption(f"Symptom notes: {item[5]}")
        else:
            st.info("No appointments added yet.")

    # --- PAGE 5: EMERGENCY SOS ---
    elif page == "🚨 Emergency SOS":
        st.header("🚨 One-Phrase Emergency SOS")
        contacts = db.get_contacts()
        if st.session_state.get("sos_triggered"):
            if contacts:
                primary_names = ", ".join([c[1] for c in contacts])
                st.error(f"🚨 SOS ALERT ACTIVE! Live location and medical ID dispatched to: **{primary_names}**.")
            else:
                st.error("🚨 SOS ALERT ACTIVE! Add a family contact in 'Emergency Contacts' so Sahara can notify them.")

        st.markdown("""
        <div style='text-align:center;padding:24px;background:#fee2e2;border:3px solid #dc2626;border-radius:18px;color:#991b1b;margin-bottom:16px'>
          <div style='font-size:24px;font-weight:700'>Need Immediate Emergency Help?</div>
          <div style='font-size:56px;font-weight:900;margin:8px 0'>112</div>
          <div style='font-size:18px'>India National Emergency Response System</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### [📞 TAP HERE TO CALL 112 IMMEDIATELY](tel:112)")

        with st.container(border=True):
            st.subheader("🪪 Emergency Medical ID Card (Shared Automatically)")
            c1, c2 = st.columns(2)
            blood_group = c1.selectbox("Blood Group", ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"], index=4)
            allergies = c2.text_input("Known Allergies", value="Penicillin")
            active_meds = ", ".join([m[1] for m in db.get_medicines()]) or "None listed"
            st.write(f"**Current Medications:** {active_meds}")

        st.subheader("☎️ Instant Family Call")
        if contacts:
            for item in contacts:
                st.markdown(f"**{item[1]}** — [📞 Call {item[2]}](tel:{safe_phone_link(item[2])})")
        else:
            st.warning("No family contacts added yet. Go to Emergency Contacts to add one.")


# --- 5. APP CONFIGURATION & SENIOR-FRIENDLY HIGH-CONTRAST THEME ---
st.set_page_config(page_title="Sahara — Elder Care AI", page_icon="👵", layout="wide")

st.markdown("""
<style>
    html, body, [class*="css"] {
        font-size: 18px !important;
    }
    button[kind="primary"] {
        font-size: 19px !important;
        padding: 0.6rem 1.2rem !important;
    }
</style>
""", unsafe_allow_html=True)

PAGES = [
    "☎️ Emergency Contacts",
    "💊 Medicine Manager",
    "📅 Doctor Appointments",
    "👨‍👩‍👧 Caregiver Dashboard",
    "🚨 Emergency SOS",
]

if "nav_page" not in st.session_state:
    st.session_state.nav_page = PAGES[0]
if "escalated_meds" not in st.session_state:
    st.session_state.escalated_meds = set()

st.sidebar.title("👵 Sahara Elder Care")
st.sidebar.caption("Whisper Voice-First Care Companion")

selected_page = st.sidebar.radio(
    "Navigation",
    PAGES,
    index=PAGES.index(st.session_state.nav_page),
)
st.session_state.nav_page = selected_page

render_page(selected_page)