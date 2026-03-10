"""
Flask application initialization.
"""

from flask import Flask
from config import FLASK_DEBUG

def create_app():
    """Create and configure Flask application."""
    import os
    from pathlib import Path
    
    # Get the app directory
    app_dir = Path(__file__).parent
    
    app = Flask(
        __name__,
        template_folder=str(app_dir / 'templates'),
        static_folder=str(app_dir / 'static'),
        static_url_path='/static'
    )
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max file size
    app.config['UPLOAD_FOLDER'] = '/tmp'  # Temporary upload folder
    
    # Register blueprints
    from app.routes import bp
    app.register_blueprint(bp)
    
    return app

