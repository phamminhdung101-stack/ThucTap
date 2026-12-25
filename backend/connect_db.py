import os
import threading
import mysql.connector
from mysql.connector import pooling
from contextlib import contextmanager

DB_CONFIG = {
    "host": os.environ.get("DB_HOST", "localhost"),
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASSWORD", ""),
    "database": os.environ.get("DB_NAME", "house_prediction"),
    "port": int(os.environ.get("DB_PORT", 3306)),
    "charset": "utf8mb4",
}

_POOL_LOCK = threading.Lock()
_DB_POOL = None


def _get_pool():
    global _DB_POOL
    if _DB_POOL is None:
        with _POOL_LOCK:
            if _DB_POOL is None:
                _DB_POOL = pooling.MySQLConnectionPool(
                    pool_name="houseai_pool",
                    pool_size=int(os.environ.get("DB_POOL_SIZE", 8)),
                    pool_reset_session=True,
                    **DB_CONFIG,
                )
    return _DB_POOL


def get_connection():
    try:
        return _get_pool().get_connection()
    except Exception:
        return mysql.connector.connect(**DB_CONFIG)


@contextmanager
def get_cursor(dictionary=True):
    conn = get_connection()
    cursor = None
    try:
        cursor = conn.cursor(dictionary=dictionary)
        yield cursor, conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        if cursor is not None:
            cursor.close()
        conn.close()


def _ensure_index(cursor, db_name: str, table: str, index_name: str, columns_sql: str):
    """Tạo index an toàn nếu chưa tồn tại (không ảnh hưởng dữ liệu)."""
    cursor.execute("""
        SELECT COUNT(*) FROM INFORMATION_SCHEMA.STATISTICS
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND INDEX_NAME = %s
    """, (db_name, table, index_name))
    exists = cursor.fetchone()[0]
    if not exists:
        cursor.execute(f"CREATE INDEX `{index_name}` ON `{table}` ({columns_sql})")
        print(f"Created index {index_name} on {table}({columns_sql})")


def init_db():
    """Create database and tables if they don't exist."""
    # Connect without specifying DB first
    conn = mysql.connector.connect(
        host=DB_CONFIG["host"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
        charset=DB_CONFIG["charset"],
    )
    cursor = conn.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    cursor.execute(f"USE {DB_CONFIG['database']}")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            username    VARCHAR(64) UNIQUE NOT NULL,
            password    VARCHAR(256) NOT NULL,
            fullname    VARCHAR(128) NOT NULL,
            email       VARCHAR(128) UNIQUE NOT NULL,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            username    VARCHAR(64) UNIQUE NOT NULL,
            password    VARCHAR(256) NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS houses (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            title       VARCHAR(256),
            city        VARCHAR(128),
            district    VARCHAR(128),
            street      VARCHAR(256),
            area        FLOAT,
            floors      INT,
            bedrooms    INT,
            bathrooms   INT,
            frontage    FLOAT,
            road_width  FLOAT,
            house_type  VARCHAR(64),
            direction   VARCHAR(64),
            legal       VARCHAR(64),
            price       FLOAT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            user_id     INT NOT NULL,
            city        VARCHAR(128),
            district    VARCHAR(128),
            street      VARCHAR(256),
            area        FLOAT,
            house_type  VARCHAR(64),
            bedrooms    INT,
            bathrooms   INT,
            floors      INT,
            pred_price  FLOAT,
            min_price   FLOAT,
            max_price   FLOAT,
            confidence  FLOAT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id           INT AUTO_INCREMENT PRIMARY KEY,
            user_id      INT NOT NULL,
            session_name VARCHAR(256) NOT NULL DEFAULT 'Cuộc trò chuyện mới',
            created_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at   DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            session_id  INT NOT NULL,
            role        VARCHAR(16) NOT NULL,
            message     TEXT NOT NULL,
            metadata    TEXT NULL,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_feedback (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            message_id  INT NOT NULL,
            user_id     INT NOT NULL,
            rating      INT NOT NULL,
            comment     TEXT NULL,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (message_id) REFERENCES chat_messages(id) ON DELETE CASCADE,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)

    # Seed default admin if not exists
    cursor.execute("SELECT id FROM admins WHERE username='admin'")
    if not cursor.fetchone():
        cursor.execute("INSERT INTO admins (username, password) VALUES ('admin', 'admin123')")

    # Đảm bảo các index cần thiết để tăng tốc truy vấn lọc / sắp xếp
    db_name = DB_CONFIG["database"]
    for tbl, idx, cols in [
        ("houses", "idx_city", "`city`"),
        ("houses", "idx_district", "`district`"),
        ("houses", "idx_price", "`price`"),
        ("houses", "idx_house_type", "`house_type`"),
        ("houses", "idx_created_at", "`created_at`"),
        ("predictions", "idx_user_id", "`user_id`"),
        ("predictions", "idx_created_at", "`created_at`"),
        ("chat_sessions", "idx_chat_user_updated", "`user_id`, `updated_at`"),
        ("chat_messages", "idx_chat_session_id", "`session_id`"),
    ]:
        try:
            _ensure_index(cursor, db_name, tbl, idx, cols)
        except Exception as idx_err:
            print(f"[WARN] Could not ensure index {idx} on {tbl}: {idx_err}")

    conn.commit()
    cursor.close()
    conn.close()
    print("Database initialized successfully.")


if __name__ == "__main__":
    init_db()
