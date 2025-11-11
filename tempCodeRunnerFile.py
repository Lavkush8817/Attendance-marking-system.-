DB_USERS_FILE = "users.json"
DB_ATTENDANCE_FILE = "attendance.json"

def load_database(file_path):
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, 'r') as f:
            content = f.read()
            if not content:
                return []
            return json.loads(content)
    except (json.JSONDecodeError, FileNotFoundError):
        return []