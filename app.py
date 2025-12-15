import os
from datetime import datetime
from flask import (
    Flask, render_template, redirect, url_for,
    request, flash, session, send_file
)

from face_utils import (
    load_students, save_student, update_student,
    capture_faces, train_model, take_attendance_once,
    ATTENDANCE_FILE, STUDENTS_FILE
)
from email_utils import send_attendance_email

app = Flask(__name__)
app.secret_key = "change_this_secret_key"

ADMIN_USERNAME = "Nikhitha"
ADMIN_PASSWORD = "Nikhitha123"


# ---------- Login helpers ----------

def login_required(view_func):
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)
    wrapped.__name__ = view_func.__name__
    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["logged_in"] = True
            session["admin_name"] = username
            return redirect(url_for("dashboard"))
        flash("Invalid username or password", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- Dashboard & stats ----------

@app.route("/")
@login_required
def dashboard():
    students = load_students()
    total_students = len(students)

    today = datetime.now().strftime("%Y-%m-%d")
    today_present = 0

    if os.path.exists(ATTENDANCE_FILE):
        import csv
        seen = set()
        with open(ATTENDANCE_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["date"] == today and row["status"] == "Present":
                    seen.add(row["student_id"])
        today_present = len(seen)

    rate = 0
    if total_students > 0:
        rate = round((today_present / total_students) * 100, 2)

    now_str = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")

    return render_template(
        "dashboard.html",
        total_students=total_students,
        today_present=today_present,
        rate=rate,
        now=now_str
    )


# ---------- Students (list, add, edit, capture) ----------

@app.route("/students", methods=["GET", "POST"])
@login_required
def students_page():
    if request.method == "POST":
        student_id = int(request.form["student_id"])
        name = request.form["name"]
        email = request.form["parent_email"]

        created = save_student(student_id, name, email)
        if created:
            flash("Student saved. Use 'Capture Face' to record face images.", "success")
        else:
            flash("Student ID already exists. Use Edit to change details.", "danger")

        return redirect(url_for("students_page"))

    students = load_students()
    return render_template("students.html", students=students)


@app.route("/students/<int:student_id>/capture")
@login_required
def capture_student_face(student_id):
    students = load_students()
    if student_id not in students:
        flash("Student not found.", "danger")
        return redirect(url_for("students_page"))

    flash(f"Capturing face for {students[student_id]['name']} – webcam window will open.", "info")
    capture_faces(student_id)
    ok = train_model()
    if ok:
        flash("Face captured and model retrained successfully.", "success")
    else:
        flash("Training failed. Please capture more images.", "danger")
    return redirect(url_for("students_page"))


@app.route("/students/<int:student_id>/edit", methods=["GET", "POST"])
@login_required
def edit_student(student_id):
    students = load_students()
    if student_id not in students:
        flash("Student not found.", "danger")
        return redirect(url_for("students_page"))

    if request.method == "POST":
        new_id = int(request.form["student_id"])
        name = request.form["name"]
        email = request.form["parent_email"]
        update_student(student_id, new_id, name, email)
        flash("Student updated.", "success")
        return redirect(url_for("students_page"))

    info = students[student_id]
    return render_template("edit_student.html", sid=student_id, info=info)


# ---------- Attendance ----------

@app.route("/take-attendance", methods=["GET", "POST"])
@login_required
def take_attendance_page():
    if request.method == "POST":
        # "Start Attendance" button pressed
        statuses, error = take_attendance_once()
        if error:
            flash(error, "danger")
            return redirect(url_for("take_attendance_page"))

        students = load_students()
        today = datetime.now().strftime("%Y-%m-%d")
        for sid, status in statuses.items():
            info = students.get(sid)
            if not info:
                continue
            send_attendance_email(info["parent_email"], info["name"], status, today)

        flash("Attendance taken (single snapshot) and emails sent to parents.", "success")
        return redirect(url_for("take_attendance_page"))

    return render_template("take_attendance.html")


@app.route("/attendance-records")
@login_required
def attendance_records():
    rows = []
    if os.path.exists(ATTENDANCE_FILE):
        import csv
        with open(ATTENDANCE_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    return render_template("attendance_records.html", rows=rows)


@app.route("/attendance-records/download")
@login_required
def download_attendance_csv():
    if not os.path.exists(ATTENDANCE_FILE):
        flash("No attendance data to download.", "danger")
        return redirect(url_for("attendance_records"))
    return send_file(
        ATTENDANCE_FILE,
        as_attachment=True,
        download_name="attendance.csv",
        mimetype="text/csv"
    )


# ---------- Statistics ----------

@app.route("/statistics")
@login_required
def statistics():
    import csv
    from calendar import month_name  # built‑in calendar utilities [web:91][web:88]

    students = load_students()

    # 1) get month/year from query or default to current month
    today = datetime.now()
    month = int(request.args.get("month", today.month))
    year = int(request.args.get("year", today.year))

    # 2) read attendance for that month/year
    total_days_in_month = set()  # dates when attendance was taken
    per_student_present = {sid: 0 for sid in students.keys()}
    per_student_absent = {sid: 0 for sid in students.keys()}

    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                date_str = row["date"]  # yyyy-mm-dd
                y, m, d = map(int, date_str.split("-"))
                if y == year and m == month:
                    total_days_in_month.add(date_str)
                    sid = int(row["student_id"])
                    if row["status"] == "Present":
                        per_student_present[sid] = per_student_present.get(sid, 0) + 1
                    elif row["status"] == "Absent":
                        per_student_absent[sid] = per_student_absent.get(sid, 0) + 1

    total_days = len(total_days_in_month)

    stats = []
    for sid, info in students.items():
        present = per_student_present.get(sid, 0)
        absent = per_student_absent.get(sid, 0)
        if total_days > 0:
            pct = round((present / total_days) * 100, 2)  # (days present / total days) x 100 [web:89]
        else:
            pct = 0.0
        stats.append({
            "id": sid,
            "name": info["name"],
            "present": present,
            "absent": absent,
            "total_days": total_days,
            "percent": pct
        })

    # month list for dropdown (1–12)
    months = [(i, month_name[i]) for i in range(1, 13)]  # [web:91][web:94]

    return render_template(
        "statistics.html",
        stats=stats,
        selected_month=month,
        selected_year=year,
        months=months,
        month_label=month_name[month],
        total_days=total_days
    )



if __name__ == "__main__":
    app.run(debug=True)
