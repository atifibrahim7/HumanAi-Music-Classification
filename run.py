"""
Entry point for running the Flask application.
"""

from app import create_app

app = create_app()

if __name__ == '__main__':
    from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)

