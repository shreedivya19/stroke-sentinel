import os
from dotenv import load_dotenv
from .services.store import Store
load_dotenv()

def create_app(test_config=None):
    from flask import Flask, jsonify, render_template
    app = Flask(__name__, static_folder='static', template_folder='templates')
    app.config.update(SECRET_KEY=os.getenv('SECRET_KEY', 'dev-only-change-me'), MAX_CONTENT_LENGTH=int(os.getenv('MAX_AUDIO_MB', '8'))*1024*1024)
    if test_config: app.config.update(test_config)
    app.store = Store(app.config.get('DATABASE_PATH', 'data/stroke_sentinel.db'))
    from .api.routes import bp
    app.register_blueprint(bp)
    @app.get('/')
    def index(): return render_template('index.html')
    @app.get('/health')
    def health(): return jsonify(status='ok', scorer='personal-baseline fallback', medical_validation=False)
    @app.errorhandler(413)
    def too_large(_): return jsonify(error='Audio file is too large. Please record a shorter sample.'), 413
    return app
